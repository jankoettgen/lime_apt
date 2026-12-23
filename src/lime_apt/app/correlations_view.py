"""Correlations view: a 2D histogram of any two per-ion quantities against each other.

Runs `lime_apt.analysis.correlation.correlation_histogram` (fed by
`epos_correlation_fields`) on a `QThread` (see "Code conventions" in CONTRIBUTING.md); this module only calls those functions and displays the
result with pyqtgraph, no analysis logic of its own.

Corresponds to EPOSA's `plot 'CorrelationAnalysis'` (legacy MATLAB
application), which subsumes several of its special-purpose plots by
letting the user freely pick two quantities
from a dropdown instead of being restricted to one fixed pair (as
`saxey_view`'s mass-vs-mass or `detector_view`'s distance-vs-ToF are).
`_FIELDS` mirrors `epos_correlation_fields`'s own documented set of names
one-for-one, adding only the display label and physical unit each needs
for an axis — the quantities themselves (including which ones exist at
all) still come entirely from `epos_correlation_fields`; nothing here
computes a derived quantity of its own. Bin count is independently
adjustable per axis, since the two chosen quantities generally have
unrelated natural scales (e.g. mass in Da against a small integer
multiplicity).

Log-color-scale image and color bar match `detector_view.py`'s
`DeadTimeView` exactly (same `pg.ColorBarItem` setup and the same shared
`ColorLevelsControl`: click, drag, double-click to auto, "Color min/max"
fields in counts; issue #32). A user-set color range is kept across a
recompute and reset by a mode switch or a new dataset. Unlike `DeadTimeView`, the pan/zoom limits are the
histogram's own data-derived edges (`_position_image`), not a hardcoded
zero floor: several of the selectable quantities (the reconstruction and
detector coordinates) are legitimately negative, so zero is not a
meaningful floor for every field the way it is for `DeadTimeView`'s fixed
distance/ToF-difference pair.

Both axes get `enableAutoSIPrefix(False)`, matching `mass_spectrum_view`/
`detector_view`/`pme_volume_view`, so a value in Da, mm, V or ns doesn't
get silently rescaled to a k-/M-prefixed unit.

A `_mode_combo` picks between two entirely different displays of the same
two-axis setup, following the show/hide-a-second-plot-widget pattern
`coevaporation_view.py` uses for its species matrix (rather than reusing
one image item for both, the way `saxey_view`'s raw/significance toggle
does — that works there because both of *its* modes are still images; here
one mode is an image and the other a 1D curve):

- "2D histogram" (`_show_histogram`): the existing image, unchanged.
- "PME profile" (`_show_pme_profile`): `lime_apt.analysis.multiplicity.
  multiplicity_profile_by_field` over the x-axis quantity alone, plotted as
  a curve with error bars over events (see `MultiplicityProfileByField`)
  on `self._profile_plot`. The y-axis
  quantity, its bin count, and the color bar are all meaningless here (PME
  only depends on one field, not two), so `_on_mode_changed` hides them
  along with `self._plot` itself. The main reason to reach for this mode
  over `pme_volume_view`'s spatial PME profile is to plot PME against a
  *non*-spatial per-ion quantity — standing voltage, in particular, which
  rises roughly monotonically over the course of a measurement — so an
  apparent PME trend over position can be checked against whether it is
  really just a trend over measurement progress (see `_update_explanation`).
  PME is a fraction, never negative, so `_position_profile` floors the
  y-axis pan/zoom limit at 0 (issue raised alongside this feature) the same
  way `multiplicity_view.py`'s bar chart floors its own axes at 0 — unlike
  the x-axis quantity, which several selectable fields make legitimately
  negative, so it is left unbounded, same reasoning as `_position_image`
  above.

  `_min_ions_spin` filters out bins with fewer than that many ions before
  they are ever plotted: a low-count bin has both an unreliable estimate
  and a needlessly wide error bar. Filtering only touches display: it re-slices the already
  computed `MultiplicityProfileByField` (`_last_profile_result`) rather
  than re-running `multiplicity_profile_by_field` on the worker thread,
  since `n_ions` is already known per bin. Default 100 is chosen so that
  typical bins (given `DEFAULT_BINS` over a normal-sized dataset) pass the
  filter; sparsely populated bins are not necessarily a sign of a
  measurement problem — small bins simply exist wherever the x-axis
  quantity's range is unevenly sampled — but a run interrupted by a scout
  scan or similar produces a bin range with too few ions to trust, which
  is exactly what this threshold is for (see `_update_explanation`).

`"pslep"` needs no special handling here: `epos_correlation_fields` itself
forward-fills each event's first-ion `pslep` value onto every ion of that
event before this view ever sees it (`_forward_fill_first_ion` in
`analysis/correlation.py`). Without that, plotting anything against raw
`pslep` — the 2D histogram just as much as the PME profile — would put
every non-first ion of every multiple event at `pslep == 0` (that value
is simply not recorded for them), producing an artificial PME spike and
count pile-up in whichever bin contains 0, confirmed on a real
dataset: the first of 200 bins showed a PME about twice that of its
neighbors, purely from this pile-up. See `_update_explanation`
for the note shown to the user.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from lime_apt.analysis.correlation import (
    CorrelationHistogram,
    correlation_axis,
    correlation_histogram,
    epos_correlation_fields,
)
from lime_apt.analysis.depth import DepthDirection, depth_direction, profile_over_depth
from lime_apt.analysis.multiplicity import (
    MultiplicityProfileByField,
    multiplicity_profile_by_field,
)
from lime_apt.app._busy import BusyThread
from lime_apt.app._color_levels_common import (
    ColorLevelsControl,
    RangeColorBarItem,
    auto_range,
)
from lime_apt.app._compute_when_shown import HoldComputationsMixin
from lime_apt.app._error_common import ErrorBanner
from lime_apt.app._explanation_common import CollapsibleExplanation
from lime_apt.app._gl_volume_common import wrap_controls_row
from lime_apt.app._layout_metrics import page_layout
from lime_apt.app._number_fields import SpinBox
from lime_apt.app._plot_common import (
    ZOOM_TIP,
    FittedLabelMixin,
    IntegerTickAxisItem,
    on_theme_changed,
    pan_with_right_drag,
    reset_on_double_click,
    restyle_axes,
    restyle_view,
    set_depth_axis_label,
    set_rubber_band_color,
    theme_color,
)
from lime_apt.app._plot_data import annotate_export, column_name
from lime_apt.app._plot_export import control_parameters, register_plot
from lime_apt.app._shown_result import result_cleared, result_shown
from lime_apt.app._view_settings import ViewSettings

# One entry per key `epos_correlation_fields` returns, in the order the
# combo boxes list them; `units=None` for the two dimensionless integer
# quantities (multiplicity, pulse count) leaves pyqtgraph's axis label
# without a unit suffix instead of showing a meaningless empty one.
_FIELDS: dict[str, tuple[str, str | None]] = {
    "x": ("x (reconstruction)", "nm"),
    "y": ("y (reconstruction)", "nm"),
    "z": ("z (reconstruction)", "nm"),
    "det_x": ("Detector x", "mm"),
    "det_y": ("Detector y", "mm"),
    "detector_radius": ("Detector radius", "mm"),
    "multiplicity": ("Multiplicity", None),
    "pslep": ("Pulses since previous event", None),
    "voltage": ("Standing voltage", "V"),
    "mass": ("m/n", "Da"),
    "tof": ("Time of flight", "ns"),
}
# The fields that take integer values only: their axes get ticks on integers only.
_INTEGER_FIELDS = {"multiplicity", "pslep"}

DEFAULT_FIELD_A = "mass"
DEFAULT_FIELD_B = "tof"
DEFAULT_BINS = 200

_MODES = {
    "histogram": "2D histogram",
    "pme_profile": "PME profile (vs. x-axis)",
}
DEFAULT_MODE = "histogram"
DEFAULT_MIN_IONS_PER_BIN = 100


class _ProfileAxisItem(FittedLabelMixin, IntegerTickAxisItem):
    """The profile's bottom axis: integer ticks for an integer quantity, and the long depth label whole."""


class CorrelationsWorker(BusyThread):
    """Extracts the chosen field(s) and computes a `CorrelationHistogram` or `MultiplicityProfileByField` off the GUI thread.

    `field_b`/`bins_b` are only used, and only read, in `mode ==
    "histogram"` — in `"pme_profile"` the result depends on `field_a` (and
    its own bin count) alone, so nothing about `field_b` is ever touched.
    """

    finished_result = Signal(object, str, object)  # result, mode, depth direction (PME profile over z) or None
    failed = Signal(str)

    def __init__(
        self,
        epos,
        mode: str,
        field_a: str,
        field_b: str,
        bins_a: int,
        bins_b: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._epos = epos
        self._mode = mode
        self._field_a = field_a
        self._field_b = field_b
        self._bins_a = bins_a
        self._bins_b = bins_b
        # Largest value of each axis' quantity, read by the view for its bin note.
        self.maxima: tuple[float, float] | None = None

    def run(self) -> None:
        try:
            # The fields as they are, not float64 copies (issue #51: 0.5 GiB each on 65 million
            # ions): both computations compare and bin every value as a float64 anyway
            # (`fast_histogram` converts element by element, NumPy promotes against the float64
            # edges), so the result is the same.
            fields = epos_correlation_fields(self._epos)
            a = np.asarray(fields[self._field_a])
            direction = None
            if self._mode == "pme_profile":
                if self._field_a == "z":
                    direction = depth_direction(a)
                mult = np.asarray(fields["multiplicity"])
                result = multiplicity_profile_by_field(
                    a, mult, n_bins=self._bins_a, event=self._epos.event
                )
            else:
                b = np.asarray(fields[self._field_b])
                # Axes from min to max, the ions at the maximum counted in the last bin
                # (`close_last_bin`), an integer quantity's bins on the whole numbers (issue #99).
                axis_a = correlation_axis(a, self._bins_a, self._field_a in _INTEGER_FIELDS)
                axis_b = correlation_axis(b, self._bins_b, self._field_b in _INTEGER_FIELDS)
                self.maxima = (float(np.max(a)), float(np.max(b)))
                result = correlation_histogram(
                    a, b, axis_a.n_bins, axis_a.range, axis_b.n_bins, axis_b.range,
                    close_last_bin=True,
                )
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        self.finished_result.emit(result, self._mode, direction)


class CorrelationsView(HoldComputationsMixin, QWidget):
    """Freely chosen 2D histogram of two per-ion quantities ("Correlations") for one dataset: any two per-ion quantities, log color scale."""

    EXPORT_VIEW_TITLE = "Correlations"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._dataset = None
        self._worker: CorrelationsWorker | None = None
        self._last_a_edges: np.ndarray | None = None
        self._last_b_edges: np.ndarray | None = None
        self._last_profile_edges: np.ndarray | None = None
        self._last_profile_y_max: float | None = None
        self._last_profile_result: MultiplicityProfileByField | None = None
        self._last_profile_field: str | None = None  # the field `_last_profile_result` is over
        self._last_depth_direction: DepthDirection | None = None  # which way z points, for a profile over z

        self._mode_combo = QComboBox()
        for key, label in _MODES.items():
            self._mode_combo.addItem(label, userData=key)
        self._mode_combo.setCurrentIndex(list(_MODES).index(DEFAULT_MODE))
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)

        self._field_a_combo = QComboBox()
        self._field_b_combo = QComboBox()
        for key, (label, _units) in _FIELDS.items():
            self._field_a_combo.addItem(label, userData=key)
            self._field_b_combo.addItem(label, userData=key)
        self._field_a_combo.setCurrentIndex(list(_FIELDS).index(DEFAULT_FIELD_A))
        self._field_b_combo.setCurrentIndex(list(_FIELDS).index(DEFAULT_FIELD_B))
        self._field_a_combo.currentIndexChanged.connect(self._on_field_changed)
        self._field_b_combo.currentIndexChanged.connect(self._on_field_changed)

        self._bins_a_spin = SpinBox()
        self._bins_a_spin.setRange(2, 2000)
        self._bins_a_spin.setValue(DEFAULT_BINS)
        self._bins_a_spin.setKeyboardTracking(False)
        self._bins_a_spin.valueChanged.connect(self._recompute)

        self._bins_b_spin = SpinBox()
        self._bins_b_spin.setRange(2, 2000)
        self._bins_b_spin.setValue(DEFAULT_BINS)
        self._bins_b_spin.setKeyboardTracking(False)
        self._bins_b_spin.valueChanged.connect(self._recompute)

        self._min_ions_spin = SpinBox()
        self._min_ions_spin.setRange(1, 1_000_000)
        self._min_ions_spin.setValue(DEFAULT_MIN_IONS_PER_BIN)
        self._min_ions_spin.setKeyboardTracking(False)
        self._min_ions_spin.setToolTip(
            "Bins with fewer ions than this are left out of the PME profile: their PME "
            "estimate and error bar are unreliable at low count."
        )
        self._min_ions_spin.valueChanged.connect(self._on_min_ions_changed)

        self._reset_zoom_button = QPushButton("Reset zoom")
        self._reset_zoom_button.setToolTip("Or double-click the plot.")
        self._reset_zoom_button.clicked.connect(self._reset_zoom)

        # Kept as attributes (not anonymous QLabels) so _on_mode_changed can
        # hide them along with the widgets they label: the y axis and its
        # bin count are meaningless in "PME profile" mode (see the module
        # docstring), unlike the x axis's own label/combo/bin count, which
        # stay visible in both modes.
        self._y_axis_label = QLabel("y-axis:")
        self._y_bins_label = QLabel("Bins:")
        self._min_ions_label = QLabel("Minimum ions per bin:")

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Mode:"))
        controls.addWidget(self._mode_combo)
        controls.addWidget(QLabel("x-axis:"))
        controls.addWidget(self._field_a_combo)
        controls.addWidget(QLabel("Bins:"))
        controls.addWidget(self._bins_a_spin)
        controls.addWidget(self._y_axis_label)
        controls.addWidget(self._field_b_combo)
        controls.addWidget(self._y_bins_label)
        controls.addWidget(self._bins_b_spin)
        controls.addWidget(self._min_ions_label)
        controls.addWidget(self._min_ions_spin)
        controls.addWidget(self._reset_zoom_button)

        # Remembered across sessions (`_view_settings`): mode, quantities, bins, minimum ions per
        # bin. Not the zoom or the color range.
        self._view_settings = ViewSettings(self)
        for key, widget in (
            ("mode", self._mode_combo), ("x_field", self._field_a_combo), ("y_field", self._field_b_combo),
            ("x_bins", self._bins_a_spin), ("y_bins", self._bins_b_spin), ("min_ions_per_bin", self._min_ions_spin),
        ):  # fmt: skip
            self._view_settings.add_control(key, widget)
        controls.addWidget(self._view_settings.reset_button())
        controls.addStretch()

        self._explanation_label = CollapsibleExplanation()
        self._explanation_label.set_code_reference("Correlations")

        self._error_banner = ErrorBanner()
        # Says what the bins of an integer axis came out as (the set count is an upper limit).
        self._bins_note = QLabel()
        self._bins_note.setWordWrap(True)
        self._bins_note.setVisible(False)

        self._plot = pg.PlotWidget(axisItems={side: IntegerTickAxisItem(side, integer=False) for side in ("bottom", "left")})
        self._plot.getAxis("bottom").enableAutoSIPrefix(False)
        self._plot.getAxis("left").enableAutoSIPrefix(False)
        view_box = self._plot.getViewBox()
        view_box.setMouseMode(pg.ViewBox.RectMode)
        pan_with_right_drag(view_box)
        reset_on_double_click(view_box, self._reset_zoom)

        self._image = pg.ImageItem()
        self._plot.addItem(self._image)

        self._color_bar = RangeColorBarItem(colorMap="viridis", label="count (ions)", colorMapMenu=False)
        self._color_bar.setImageItem(self._image, insert_in=self._plot.getPlotItem())
        # Click, drag, double-click and "Color min/max" fields in counts (issue #32).
        self._color_levels = ColorLevelsControl(self._color_bar, self)
        self._color_levels.add_to(controls)

        self._profile_plot = pg.PlotWidget(axisItems={"bottom": _ProfileAxisItem("bottom", integer=False)})
        self._profile_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self._profile_plot.getAxis("left").enableAutoSIPrefix(False)
        self._profile_plot.setLabel("left", "PME (fraction, mult. > 1)")
        self._profile_plot.setToolTip(ZOOM_TIP)
        profile_view_box = self._profile_plot.getViewBox()
        # RectMode, matching self._plot above (and interface_view.py's
        # proxigram, the same kind of PME-vs-one-quantity plot this mode
        # switches to): a left-button drag inside the plot draws a
        # rectangle to zoom both axes at once. _apply_theme already styles
        # this view box's rubber band (set_rubber_band_color below) — it
        # was simply never switched into the mode that draws one.
        profile_view_box.setMouseMode(pg.ViewBox.RectMode)
        pan_with_right_drag(profile_view_box)
        reset_on_double_click(profile_view_box, self._reset_zoom)
        self._profile_curve = self._profile_plot.plot(
            [], [], pen=pg.mkPen(width=1), symbol="o", symbolSize=5, symbolPen=None
        )
        annotate_export(self._profile_curve, y_name="PME fraction")  # 0-1, no unit (issue #142)
        self._profile_errorbars = pg.ErrorBarItem(x=np.array([]), y=np.array([]), beam=0.0)
        self._profile_plot.addItem(self._profile_errorbars)

        # Both plots occupy the same row; only one is ever visible at a
        # time (_on_mode_changed), following the same show/hide-a-second-
        # widget pattern coevaporation_view.py uses for its species matrix.
        plots = QHBoxLayout()
        plots.addWidget(self._plot)
        plots.addWidget(self._profile_plot)

        layout = page_layout(self)
        layout.addWidget(wrap_controls_row(controls))
        layout.addWidget(self._error_banner)
        layout.addWidget(self._bins_note)
        layout.addWidget(self._explanation_label)
        layout.addLayout(plots)

        self._update_axis_labels()
        self._update_explanation()
        self._update_mode_visibility()

        on_theme_changed(self._apply_theme)
        self._apply_theme()
        register_plot(self, self._plot, "2D histogram")
        register_plot(self, self._profile_plot, "PME profile")
        self._view_settings.restore()

    def plot_parameters(self) -> dict:
        """The settings that determine the plot of the current mode (issue #27, `_plot_export`)."""
        if self._current_mode() == "pme_profile":
            parameters = control_parameters([
                ("Mode", self._mode_combo),
                ("x-axis", self._field_a_combo),
                ("Bins", self._bins_a_spin),
                ("Minimum ions per bin", self._min_ions_spin),
            ])
            parameters["PME fraction"] = "fraction of ions in events of multiplicity > 1, per bin, error over events"
            if self._last_profile_field == "z" and self._last_depth_direction is not None:
                direction = self._last_depth_direction
                parameters["depth direction"] = {"sign": direction.sign, "correlation": direction.correlation, "assumed": direction.assumed}
        else:
            parameters = control_parameters([
                ("Mode", self._mode_combo),
                ("x-axis", self._field_a_combo),
                ("Bins, x-axis", self._bins_a_spin),
                ("y-axis", self._field_b_combo),
                ("Bins, y-axis", self._bins_b_spin),
            ])
        parameters["ions"] = "all ions"
        if self._current_mode() == "pme_profile" or self._last_a_edges is None or self._last_b_edges is None:
            parameters["binning"] = "equal bins over the full range of the data on the axis"
        else:
            parameters["binning"] = (
                "equal bins from the minimum to the maximum of the data on each axis, every ion counted (the last bin includes its upper edge); "
                "integer quantities: bins centered on the whole numbers, each of the same whole number "
                "of integers, the set bin count an upper limit"
            )
            x_unit, y_unit = _FIELDS[self._current_field_a()][1], _FIELDS[self._current_field_b()][1]
            parameters[column_name("x-axis edges", x_unit or "")] = [float(self._last_a_edges[0]), float(self._last_a_edges[-1])]
            parameters["x-axis bins used"] = int(self._last_a_edges.size - 1)
            parameters[column_name("y-axis edges", y_unit or "")] = [float(self._last_b_edges[0]), float(self._last_b_edges[-1])]
            parameters["y-axis bins used"] = int(self._last_b_edges.size - 1)
        return parameters

    def _apply_theme(self, *_args) -> None:
        restyle_view(self._plot)
        restyle_axes(self._color_bar)
        set_rubber_band_color(self._plot.getViewBox(), theme_color("accent"))
        restyle_view(self._profile_plot)
        set_rubber_band_color(self._profile_plot.getViewBox(), theme_color("accent"))
        self._profile_curve.setPen(pg.mkPen(theme_color("accent"), width=1))
        self._profile_curve.setSymbolBrush(theme_color("accent"))

    def set_dataset(self, dataset) -> None:
        self._dataset = dataset
        self._last_a_edges = None
        self._last_b_edges = None
        self._last_profile_edges = None
        self._last_profile_y_max = None
        self._color_levels.reset_to_auto()
        self._clear_result()
        self._recompute()

    def _clear_result(self) -> None:
        """Remove the histogram and the PME profile on display: nothing of another dataset, and
        nothing older under the banner of a failed computation (issue #137, `_shown_result`)."""
        result_cleared(self)
        self._last_profile_result = None
        self._image.clear()
        self._profile_curve.clear()
        self._profile_errorbars.setData(x=np.array([]), y=np.array([]), top=None, bottom=None)
        self._bins_note.setText("")
        self._bins_note.setVisible(False)

    def _current_mode(self) -> str:
        return self._mode_combo.currentData() or DEFAULT_MODE

    def _current_field_a(self) -> str:
        return self._field_a_combo.currentData() or DEFAULT_FIELD_A

    def _current_field_b(self) -> str:
        return self._field_b_combo.currentData() or DEFAULT_FIELD_B

    def _update_axis_labels(self) -> None:
        label_a, units_a = _FIELDS[self._current_field_a()]
        label_b, units_b = _FIELDS[self._current_field_b()]
        self._plot.setLabel("bottom", label_a, units=units_a)
        self._plot.setLabel("left", label_b, units=units_b)
        self._plot.getAxis("bottom").set_integer(self._current_field_a() in _INTEGER_FIELDS)
        self._plot.getAxis("left").set_integer(self._current_field_b() in _INTEGER_FIELDS)
        self._profile_plot.getAxis("bottom").set_integer(self._current_field_a() in _INTEGER_FIELDS)
        if self._current_field_a() == "z":
            # The PME profile over z runs over the depth (`_show_pme_profile`).
            set_depth_axis_label(self._profile_plot)
        else:
            self._profile_plot.setLabel("bottom", label_a, units=units_a)

    def _update_explanation(self) -> None:
        if self._current_mode() == "pme_profile":
            self._explanation_label.set_text(
                "PME as a function of one per-ion quantity, with error bars over events.",
                "PME (fraction of ions in multiple events, mult. > 1) as a function of the x-axis "
                "quantity alone, binned, with its statistical error "
                "per bin. The errors are calculated over events, not ions, since the ions of one "
                "event are not independent: each event contributes the ions it has in a bin. The y-axis and its bin count are hidden here: PME "
                "profile only depends on one quantity, not two. Useful for telling apart a real "
                "spatial PME trend from a drift over the course of the measurement: plot PME against "
                "standing voltage (or another quantity that tracks measurement progress) instead of "
                "position, to check whether an apparent PME variation over the specimen volume is "
                "actually just a trend over time. Bins with fewer ions than \"Minimum ions per bin\" are "
                "left out: their PME estimate is unreliable at low count. A measurement "
                "interrupted partway through — by a scout scan, for instance — can leave some "
                "bins of a non-spatial quantity like standing voltage or measurement progress "
                "sparsely populated even though the overall dataset is large; raise the threshold "
                "if such gaps still show through as noisy points. \"Pulses since previous event\" "
                "(pslep) is only recorded on an event's first ion; every later ion of the same "
                "event is forward-filled to that value here, since otherwise all of them would "
                "pile up at pslep = 0 regardless of the event's actual pulse gap and inflate the "
                "PME of whichever bin contains 0."
            )
        else:
            self._explanation_label.set_text(
                "2D histogram of any two per-ion quantities against each other.",
                "2D histogram of any two per-ion quantities against each other (logarithmic color "
                "scale), generalizing the fixed mass-vs-mass and distance-vs-ToF views elsewhere in "
                "this app to any pair of the quantities above. \"Pulses since previous event\" "
                "(pslep) is only recorded on an event's first ion; every later ion of the same "
                "event is forward-filled to that value here, since otherwise all of them would "
                "pile up at pslep = 0 regardless of the event's actual pulse gap. Every ion is "
                "counted: the last bin of an axis includes its upper edge, so ions at the largest value of a quantity are in it. The bins run from "
                "the smallest to the largest value found (the axes and the data export show the "
                "actual edges). For the two integer quantities (multiplicity, pulses since the "
                "previous event) the bins are centered on the whole numbers and each covers the same "
                "whole number of integers; \"Bins\" is then an upper limit, and the note above the "
                "plot says how many bins were used."
            )

    def _update_mode_visibility(self) -> None:
        is_profile = self._current_mode() == "pme_profile"
        self._plot.setVisible(not is_profile)
        self._profile_plot.setVisible(is_profile)
        self._y_axis_label.setVisible(not is_profile)
        self._field_b_combo.setVisible(not is_profile)
        self._y_bins_label.setVisible(not is_profile)
        self._bins_b_spin.setVisible(not is_profile)
        self._min_ions_label.setVisible(is_profile)
        self._min_ions_spin.setVisible(is_profile)
        # The PME profile has no color scale: its fields would stand there without effect (issue #118).
        self._color_levels.set_fields_visible(not is_profile)

    def _on_mode_changed(self, *_args) -> None:
        self._color_levels.reset_to_auto()
        self._update_explanation()
        self._update_mode_visibility()
        self._recompute()

    def _on_field_changed(self, *_args) -> None:
        self._update_axis_labels()
        self._recompute()

    def _on_min_ions_changed(self, *_args) -> None:
        # The threshold only re-slices the already computed profile
        # (n_ions per bin is already known), so this redraws without
        # going back to the worker thread.
        if self._last_profile_result is not None:
            self._show_pme_profile(self._last_profile_result)

    def _set_controls_enabled(self, enabled: bool) -> None:
        for widget in (
            self._mode_combo, self._field_a_combo, self._field_b_combo, self._bins_a_spin, self._bins_b_spin,
        ):
            widget.setEnabled(enabled)

    def _on_worker_finished(self) -> None:
        # A bound method, not a lambda capturing `self`: the worker is the view's child, so a
        # lambda held by its signal would keep the view alive through Qt (see "Code conventions" in CONTRIBUTING.md).
        self._set_controls_enabled(True)

    def _recompute(self) -> None:
        if self._dataset is None or self._held("_recompute"):
            return
        if self._worker is not None and self._worker.isRunning():
            return

        self._error_banner.clear()
        self._set_controls_enabled(False)
        self._worker = CorrelationsWorker(
            self._dataset.epos,
            self._current_mode(),
            self._current_field_a(),
            self._current_field_b(),
            self._bins_a_spin.value(),
            self._bins_b_spin.value(),
            self,
        )
        self._worker.finished_result.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.start()

    def _on_result(
        self,
        result: CorrelationHistogram | MultiplicityProfileByField,
        mode: str,
        direction: DepthDirection | None = None,
    ) -> None:
        result_shown(self)
        if mode == "pme_profile":
            self._last_profile_field = self._current_field_a()  # the field this result is over
            self._last_depth_direction = direction
            self._show_pme_profile(result)
        else:
            maxima = getattr(self._worker, "maxima", None)
            self._show_histogram(result, maxima)

    def _show_histogram(
        self, result: CorrelationHistogram, maxima: tuple[float, float] | None = None
    ) -> None:
        counts = result.counts.astype(np.float64)
        with np.errstate(divide="ignore"):
            log_counts = np.where(counts > 0, np.log10(counts), np.nan)
        self._image.setImage(log_counts, autoLevels=False)
        self._position_image(result.a_edges, result.b_edges)
        self._update_bins_note(result, maxima)

        lo, hi = auto_range(log_counts)
        self._color_levels.set_auto_levels(lo, hi)

    def _update_bins_note(
        self, result: CorrelationHistogram, maxima: tuple[float, float] | None = None
    ) -> None:
        notes = []
        for index, (axis, field, edges, spin) in enumerate((
            ("x", self._current_field_a(), result.a_edges, self._bins_a_spin),
            ("y", self._current_field_b(), result.b_edges, self._bins_b_spin),
        )):
            if field not in _INTEGER_FIELDS:
                continue
            n_used = int(edges.size - 1)
            width = round(float(edges[1] - edges[0]))
            per_bin = "one integer per bin" if width == 1 else f"{width} integers per bin"
            notes.append(
                f"{axis} axis ({_FIELDS[field][0]}): {n_used} bins, {per_bin} "
                f"(the bin count set, {spin.value()}, is an upper limit)."
            )
            last_lo, last_hi = round(float(edges[-2]) + 0.5), round(float(edges[-1]) - 0.5)
            if maxima is not None and last_hi > maxima[index]:
                notes[-1] += f" Last bin {last_lo}–{last_hi}, maximum {round(maxima[index])}."
        self._bins_note.setText(" ".join(notes))
        self._bins_note.setVisible(bool(notes))

    def _show_pme_profile(self, result: MultiplicityProfileByField) -> None:
        self._last_profile_result = result
        tip = ZOOM_TIP
        if self._last_profile_field == "z" and self._last_depth_direction is not None:
            # A profile over z is drawn over the depth: from the top of the reconstruction (the
            # first ions, 0 nm) at the left downward (`lime_apt.analysis.depth`).
            edges, fraction, n_ions, fraction_err = profile_over_depth(
                result.edges, result.fraction, result.n_ions, result.fraction_err,
                direction=self._last_depth_direction,
            )
            result = MultiplicityProfileByField(edges, fraction, n_ions, fraction_err)
            tip += "\n" + self._last_depth_direction.describe()
        self._profile_plot.setToolTip(tip)
        centers = (result.edges[:-1] + result.edges[1:]) / 2.0
        finite = (
            np.isfinite(result.fraction)
            & np.isfinite(result.fraction_err)
            & (result.n_ions >= self._min_ions_spin.value())
        )
        self._profile_curve.setData(centers[finite], result.fraction[finite])
        self._profile_errorbars.setData(
            x=centers[finite],
            y=result.fraction[finite],
            top=result.fraction_err[finite],
            bottom=result.fraction_err[finite],
            beam=(centers[1] - centers[0]) * 0.2 if centers.size > 1 else 0.0,
        )
        # nan out excluded bins (rather than pass the raw arrays) so
        # _position_profile's own isfinite-based y-range calc ignores them
        # too, the same as the curve/error bars above.
        self._position_profile(
            result.edges,
            np.where(finite, result.fraction, np.nan),
            np.where(finite, result.fraction_err, np.nan),
        )

    def _on_failed(self, message: str) -> None:
        self._clear_result()
        self._error_banner.show_error("Failed to compute the correlations", message)

    def _position_image(self, a_edges: np.ndarray, b_edges: np.ndarray) -> None:
        """Frame the image and cap its pan/zoom range to the histogram's own data-derived edges.

        Unlike `DeadTimeView._position_image`, the floor is not hardcoded
        to zero: several selectable quantities (the reconstruction and
        detector coordinates) are legitimately negative, so `a_edges`/
        `b_edges` — the actual edges `correlation_axis` gave
        whichever fields are currently selected — are the only bounds that
        are always physically meaningful here, whatever the two chosen
        quantities happen to be.
        """
        self._last_a_edges = a_edges
        self._last_b_edges = b_edges
        x_lo, x_hi = float(a_edges[0]), float(a_edges[-1])
        y_lo, y_hi = float(b_edges[0]), float(b_edges[-1])
        self._image.setRect(x_lo, y_lo, x_hi - x_lo, y_hi - y_lo)
        self._set_view_range(x_lo, x_hi, y_lo, y_hi)
        self._plot.getViewBox().setLimits(xMin=x_lo, xMax=x_hi, yMin=y_lo, yMax=y_hi)

    def _set_view_range(self, x_lo: float, x_hi: float, y_lo: float, y_hi: float) -> None:
        self._plot.getViewBox().setRange(xRange=(x_lo, x_hi), yRange=(y_lo, y_hi), padding=0.02)

    def _position_profile(self, edges: np.ndarray, fraction: np.ndarray, fraction_err: np.ndarray) -> None:
        """Frame the PME curve and floor its y-axis pan/zoom limit at 0 — PME is a fraction, never negative.

        Unlike `_position_image`'s x/y edges, the x axis here is left
        unbounded past `edges`' own range (several selectable quantities,
        e.g. reconstruction coordinates, are legitimately negative — same
        reasoning as `_position_image`); only the y axis (PME itself) gets
        the non-negative floor, the same way `multiplicity_view.py`'s bar
        chart floors both of its axes at 0 for the same reason.
        """
        self._last_profile_edges = edges
        finite = np.isfinite(fraction) & np.isfinite(fraction_err)
        y_hi = float(np.max(fraction[finite] + fraction_err[finite])) * 1.05 if finite.any() else 1.0
        self._last_profile_y_max = y_hi
        x_lo, x_hi = float(edges[0]), float(edges[-1])
        view_box = self._profile_plot.getViewBox()
        view_box.setRange(xRange=(x_lo, x_hi), yRange=(0.0, y_hi), padding=0.02)
        view_box.setLimits(yMin=0.0)

    def _reset_zoom(self) -> None:
        if self._current_mode() == "pme_profile":
            if self._last_profile_edges is None or self._last_profile_y_max is None:
                return
            x_lo, x_hi = float(self._last_profile_edges[0]), float(self._last_profile_edges[-1])
            self._profile_plot.getViewBox().setRange(
                xRange=(x_lo, x_hi), yRange=(0.0, self._last_profile_y_max), padding=0.02
            )
            return
        if self._last_a_edges is None or self._last_b_edges is None:
            return
        self._set_view_range(
            float(self._last_a_edges[0]), float(self._last_a_edges[-1]),
            float(self._last_b_edges[0]), float(self._last_b_edges[-1]),
        )
