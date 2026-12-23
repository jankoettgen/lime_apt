"""Meta analysis (issue #114): several measurements of a series compared in one place.

Not a view of one dataset: the page is reached through the "Meta analysis" entry above the dataset
list (`main_window.py`), loads its own files and keeps only what it extracted from them. No
analysis logic here (see "Code conventions" in CONTRIBUTING.md): the numbers come from
`lime_apt.analysis.compare` (extraction, values, fits) and the session file from
`lime_apt.io.compare_session`; this module shows and edits them.

- **Measurements table**: one row per .epos file with its range file (chosen per row, or one
  for all rows), its status (pending, computing, done, failed, outdated, and the pairs computed with
  other isotopes), the pairs shown as found in its range file (with the overlap warning of the field
  view), and the metadata entered by hand (an .epos file holds none; the date is proposed from the
  file).
- **Settings common to all measurements**: the pairs shown ("Pairs", several at once; the field of
  every charge state pair of a range file is computed, issue #125, so choosing others needs no
  computing), the isotopes of each pair (proposed per range file, or chosen: then only that pair is
  computed again), the pixel size and the projection of the local values (top view, or a side view
  at an angle, `_projection_control.ProjectionControl` as in the Field and 3D volume tabs; issue
  #126), the minimum occupancy per local quantity. Another pixel size or projection marks the whole
  result outdated, other isotopes only that pair's field (neither is plotted until computed again);
  the minimum occupancies apply at once. A result without local atoms (a session of version 2) is
  computed again by "Compute".
- **Computing**: `MetaExtractWorker` reads one measurement after the other, extracts its result
  (`compare.extract`), or only the pairs computed with other isotopes (`compare.extract_fields`),
  and drops the dataset; progress per step, cancel between and inside the steps,
  a failure stays with its row and the others go on. The pairs of the range files are found by
  `PairScanWorker` (it takes seconds for a range file with many ranges).
- **Plot**: x and y from every quantity and the numeric metadata (the atom fraction of the
  decomposed composition with the element chosen under "Element"), error bars, the local values of
  each measurement as a point cloud in its color (more transparent the more points it has),
  colors by a numeric quantity with a color bar (the laser energy by default; measurements without
  a value gray) or per measurement (fixed order, a marker shape as second cue), fits (linear,
  quadratic, cubic) to the means and optionally to the pooled local points, unweighted or weighted;
  the fit results in a table beside it. Where field or CSR is on an axis, each pair shown is a series
  of its own: its own marker shape and outline color (`SERIES_MARKERS`, `series_colors`), fits and
  legend entry ("CSR Al²⁺/Al⁺"); the fill stays that of the measurement. PME, PMI and atom fractions
  in % or at.% (`Quantity.factor`; the session keeps fractions). The legend explains the marker types
  only, in neutral gray (issue #126): the measurements are told apart by the color bar and named only
  without one; the isotopes of each pair go into the export's parameters. It lies inside the plot,
  in a corner without a point (the y range grows at the top until one is free), or outside beside
  it ("Legend"), on screen and in an export alike. The style follows the earlier evaluation script
  (docs/user_guide.md#meta-analysis-plot), except for the y axis of PME and PMI (from 0 to a margin
  above the highest point, not 0-100 %), and `view_all` shows every point again after a computation,
  another quantity on an axis or pyqtgraph's "View All".
- **Session**: saved and opened as a `.limecompare` file; the table as CSV; the plot, its data and
  the fit results through the plot export.
"""

from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPointF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lime_apt.analysis import compare
from lime_apt.analysis.charge_states import (
    ChargeStatePair,
    charge_state_pairs,
    range_charge_states,
    restrict_pair,
    suggested_isotopes,
)
from lime_apt.app._busy import CancellableBusyThread
from lime_apt.app._color_levels_common import RangeColorBarItem
from lime_apt.app._error_common import ErrorBanner
from lime_apt.app._explanation_common import CollapsibleExplanation
from lime_apt.app._field_selection import (
    charge_label,
    has_warning,
    isotope_label,
    notes_text,
    overlap_lines,
    species_compositions,
)
from lime_apt.app._file_filters import EPOS_FILES, RANGE_FILES, SESSION_FILES
from lime_apt.app._gl_volume_common import (
    COLORMAPS,
    DEFAULT_COLORMAP,
    get_colormap,
    wrap_controls_row,
)
from lime_apt.app._layout_metrics import page_layout, panel_splitter
from lime_apt.app._number_fields import DoubleSpinBox, SpinBox, number_locale
from lime_apt.app._plot_common import (
    DARK,
    LIGHT,
    LegendSample,
    get_theme,
    on_theme_changed,
    restyle_axes,
    restyle_view,
    theme_color,
)
from lime_apt.app._plot_data import annotate_export, column_name
from lime_apt.app._plot_export import open_table_export, register_plot
from lime_apt.app._projection_control import ProjectionControl
from lime_apt.app._settings_common import make_settings
from lime_apt.app._table_copy import install_table_copy
from lime_apt.app._value_tile_common import format_value_with_error
from lime_apt.app._view_settings import ViewSettings
from lime_apt.core.pairs import Cancelled
from lime_apt.io import compare_session as cs
from lime_apt.io.epos import read_epos
from lime_apt.io.rrng import read_rrng
from lime_apt.viz.track_palette import OKABE_ITO

log = logging.getLogger(__name__)

EXPORT_VIEW_TITLE = "Meta analysis"
# The color scales: those of the other views, and the script's of the colleague whose evaluation
# this replaces (matplotlib's "managua", a diverging blue-red scale).
META_COLORMAPS = [*COLORMAPS, "managua"]
# Colors of the measurements without a color scale: Okabe-Ito (`viz.track_palette`), blue first,
# the yellow last (it is the weakest on a light background); the marker shape is the second cue.
MEASUREMENT_COLORS = [rgb for name, rgb in sorted(OKABE_ITO, key=lambda c: ("blue", "vermillion", "bluish green", "orange",
                                                                             "reddish purple", "sky blue", "yellow").index(c[0]))]  # fmt: skip
MARKERS = ["o", "s", "t", "d", "star", "h", "p", "t1"]
# Each charge state pair shown is a series of its own (issue #125), as each field series of the
# earlier evaluation script: a marker shape and an outline color. The outlines are Okabe-Ito in
# another order than the measurements' fills, vermillion first; per plot theme, since a thin line
# needs contrast with the background: the yellow is left out on both (too faint on white), the dark
# blue comes last on black (sky blue instead).
SERIES_MARKERS = ["o", "s", "d", "t1", "t", "p", "h", "star"]
_SERIES_ORDER = {
    LIGHT: ("vermillion", "blue", "bluish green", "reddish purple", "orange", "sky blue"),
    DARK: ("vermillion", "sky blue", "bluish green", "reddish purple", "orange", "blue"),
}


def series_colors() -> list[tuple[int, int, int]]:
    """The outline colors of the series, in order, for the current plot theme."""
    rgb = dict(OKABE_ITO)
    return [rgb[name] for name in _SERIES_ORDER[get_theme()]]
SERIES_OUTLINE_WIDTH = 2.0
# The local points with several pairs: in the color of their measurement (the default, as with one
# pair; compared in the report of #125) or in the outline color of their series (issue #128).
LOCAL_COLOR_MEASUREMENT = "measurement"
LOCAL_COLOR_SERIES = "series"
# Caps of the error bars (issue #128): markers of a fixed size on screen, not pyqtgraph's `beam`, whose
# width is in data units -- of x for the vertical bars and of y for the horizontal ones.
CAP_SIZE = 9
MISSING = "missing"  # a pair the measurement's range file does not have
NO_VALUE_GREY = (128, 128, 128)
# The line of each fit as in the earlier evaluation script: linear dashed, quadratic dotted, cubic
# finely dotted (a thinner pen with short dots and gaps, in units of its width).
FIT_STYLES = {1: Qt.PenStyle.DashLine, 2: Qt.PenStyle.DotLine, 3: Qt.PenStyle.CustomDashLine}
FINE_DOTS = [1.0, 1.5]
FINE_DOTS_WIDTH = 0.6  # of the other fits' width
# Names on the plot's axes where they differ from the table's (the script's "laser energy")
PLOT_NAMES = {"laser_energy_pJ": "Laser energy"}
# A y axis of these starts at 0 (unless a point lies below) and ends above the highest point
PERCENT_RANGE_KEYS = ("pme", "pme_corrected", "pmi")
VIEW_MARGIN = 0.05  # of the points' span, on each side
TOP_MARGIN = 10  # px above the plot item
LEGEND_OFFSET = 10  # px from the corner of the plot area
# The legend's share of the plot area while the plot has not been laid out (`_place_legend`)
LEGEND_SHARE = (0.4, 0.5)
LEGEND_MAX_HEIGHT = 0.5  # of the plot area; a taller legend takes two columns
LEGEND_ROOM_MARGIN = 0.03  # of the plot area's height, between the legend and the highest point below it
LEGEND_MAX_ROOM = 0.8  # the room made for the legend inside, at most this share of the plot area's height
LEGEND_MIN_PLOT = 0.35  # a legend outside stands beside the plot while the plot area keeps this share of the width
LEGEND_MIN_PLOT_HEIGHT = 0.2  # of the height, kept by the plot area above a legend below; the rest of it is cut off
# A legend below the plot is set tight: px around the entries, and between the rows (negative: a label
# brings 4 px of margin of its own above and below its text)
LEGEND_COMPACT_MARGIN = 1
LEGEND_COMPACT_ROW_SPACING = -5
CURVE_SAMPLES = 40  # points along a fit curve that the legend's corner avoids
# The legend explains the marker types (issue #126), in neutral gray; the measurements are told
# apart by the color bar (named in the legend only without one).
MEAN_LEGEND = "Mean value"
LOCAL_LEGEND = "Local value"
FIT_LEGEND = "Polynomial fit"
LOCAL_FIT_LEGEND = "Polynomial fit to local values"
LEGEND_GREY = (128, 128, 128)
LEGEND_INSIDE, LEGEND_OUTSIDE = "inside", "outside"
_SUPERSCRIPT = str.maketrans("0123456789+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺")
# The last folder a measurement or session was taken from (not a view setting: a place, not a method).
LAST_FOLDER_KEY = "meta_analysis/last_folder"

STATUS_TEXT = {cs.PENDING: "pending", cs.DONE: "done", cs.FAILED: "failed"}
OUTDATED = "outdated"

# Columns of the table: key, header, tooltip. Metadata columns are editable.
_FILE_COLUMNS = [
    ("label", "Label", "Name of the measurement in the plot and the legend. Editable."),
    ("status", "Status", ("pending: not computed yet; done; failed (the reason in the tooltip); outdated: computed "
                          "with another pixel size or projection -- compute again to plot it. \"Sb ++/+ outdated\": "
                          "that pair's field was computed with other isotopes; computing again computes only that "
                          "pair.")),
    ("pairs", "Pairs", ("The charge state pairs shown, as found in this measurement's range file, with their isotopes. A "
                        "warning sign: another ion of the range file lies on a peak of one of them (details in the "
                        "tooltip, as in the Field view); the field is computed all the same.")),
    ("epos", ".epos file", "The measurement's file (full path in the tooltip)."),
    ("rrng", "Range file", ("The measurement's range file. Double-click to choose another one, or use \"Range file for "
                            "all\" to give every row the range file of the selected row.")),
]
_METADATA_TIPS = {
    "date": "Proposed from the modification time of the .epos file (the file holds no date). Editable.",
    "efficiency": "Detection efficiency of the instrument (e.g. 0.80 for a LEAP 5000 XS, 0.55 for a LEAP 4000 X Si). "
                  "Used only for the efficiency-corrected PME.",
    "efficiency_err": "Uncertainty of the detection efficiency, for the error of the corrected PME. Empty: 0.",
}
_METADATA_COLUMNS = [(key, f"{name} ({unit})" if unit else name, _METADATA_TIPS.get(key, "Entered by hand. Editable."))
                     for key, name, unit, _numeric in cs.METADATA if key != "label"]  # fmt: skip
COLUMNS = _FILE_COLUMNS + _METADATA_COLUMNS
COLUMN_KEYS = [c[0] for c in COLUMNS]

SUMMARY = "Several measurements of a series in one plot: mean values, local values per pixel, fits."
DETAILS = (
    "Add the .epos files of a series, give each its range file, enter what you know about each "
    "measurement (laser pulse energy, temperature, ...) and compute. Each file is read, reduced to "
    "its result and dropped again, one after the other; only the results are kept, and a session "
    "file stores them (no dataset). Computing again needs the files.\n\n"
    "Mean values are exactly those the dataset's own tabs show: PME over all ions (Multiplicity), "
    "PMI, mean fragment size and the atom fractions of the decomposed composition over ranged ions "
    "(Composition), and the field of the whole measurement from every charge state pair of the range "
    "file, as the Field tab computes it for that pair (Field). Each has its error over events. Which "
    "pairs are shown is chosen under \"Pairs\", several at once, without computing again; each is "
    "then a series of its own (marker shape, outline color, fits). The range file is used as read: a "
    "species deselected in the dataset list does not apply here.\n\n"
    "Atom fraction (decomposed): the share of an element's atoms after splitting every molecular "
    "ion into its atoms (an AlO ion gives one Al and one O atom), over ranged ions -- the atom fractions "
    "of the Composition tab, not the fraction of ions. The element is chosen under \"Element\".\n\n"
    "Local values: field, PME, PMI and atom fraction per pixel of the projection chosen under "
    "\"View\" -- the top view (x–y, summed along z) or a side view at the angle θ about z (summed "
    "across it) -- at the pixel size chosen here, on the grid the Field tab and the 3D volume tab's "
    "2D map use for the same view, so each point is a pixel those maps show. Another view or pixel "
    "size needs computing again. A pixel counts with the minimum occupancy of its quantity: ions of "
    "both charge states for the field, all ions for PME, ranged ions for PMI and atom fractions.\n\n"
    "PME and PMI are shown, fitted and exported in %; a y axis of PME or PMI starts at 0 and ends a "
    "little above the highest point or error bar. "
    "After every computation and for other quantities on the axes the plot shows all points again "
    "(after zooming in, the \"A\" button of the plot, \"View All\" in its context menu or another axis "
    "brings them back too). The "
    "legend explains the marker types: outlined marker = mean value, transparent marker = local "
    "value, line = polynomial fit, and with several pairs the marker shape of each charge state ratio; "
    "the measurements are told apart by the color bar (named in the legend only without one). "
    "\"Legend: inside\" puts it into a corner without a point (the y axis grows at the top if no "
    "corner is free), \"outside\" beside the plot, or below it where beside would leave the plot too "
    "narrow; a legend too large to stand inside without covering data goes there too. An export "
    "places it by the same rules at its own size, and can leave it out. The isotopes of each "
    "pair are listed in the exported plot's parameters and the Pairs column.\n\n"
    "Fits are polynomials p0 + p1·x + p2·x² + p3·x³ by least squares; the parameters carry the "
    "units of the axes (p1 in %/(V/nm) for PME against field). With as many parameters as "
    "points a fit goes through the points: it then has no R², no errors and no q. With few "
    "measurements even a fit with one degree of freedom says little; the adjusted R² penalizes the "
    "extra parameters. A fit to the pooled local points of all measurements mixes the scatter "
    "within a measurement (over the specimen) with the scatter between measurements. Weighted fits "
    "use the errors of y; the measurements of a series usually scatter far more than their "
    "counting errors, so the parameter errors are scaled by χ²/dof, which is shown. "
    "q = (R²quadratic / R²linear − 1)·sign(p2) is the measure of an earlier evaluation script: how "
    "much the quadratic improves on the straight line, with the sign of its curvature (positive: "
    "bends up). The script, and development versions of LIME before 0.22, took the sign of p1, the "
    "slope at x = 0, which lies far outside the data and depends on where x = 0 is. The curvature, sign(p2), is given apart, "
    "and the slope and curvature at the center of the data (at the mean x of the fitted points), "
    "with their errors: what the fit says where the measurements are.\n\n"
    "PME and PMI are observed values: detection efficiency thins the true multiplicity, so "
    "measurements of instruments with different efficiency are not comparable without correction. "
    "\"PME, efficiency corrected\" corrects it with the efficiency entered for each measurement (as "
    "the Multiplicity tab does; a lower bound of the effect, since dead time loses ions of one event "
    "jointly). Fields rest on Kingham's model, about ±15 % absolute: differences between "
    "measurements of the same element are the more reliable statement."
)


def _plain_float(text: str) -> float | None:
    """A number typed into a metadata cell, in the program's number format or with a point; None for
    an empty cell. A `ValueError` for anything else."""
    text = text.strip()
    if not text:
        return None
    value, ok = number_locale().toDouble(text)
    if ok:
        return float(value)
    return float(text.replace(",", "."))


def _metadata_text(key: str, value) -> str:
    if value is None:
        return ""
    if key in cs.NUMERIC_METADATA and isinstance(value, (int, float)):
        return number_locale().toString(float(value), "g", 12)
    return str(value)


def axis_label(key: str) -> str:
    """The label of an axis showing `key`, in the style of the earlier evaluation script:
    "Field [V/nm]", "PME [%]"."""
    q = compare.quantity(key)
    name = PLOT_NAMES.get(key, q.name)
    return f"{name} [{q.unit}]" if q.unit else name


def color_bar_label(key: str) -> str:
    """The color bar's label: the axis label with a lower-case first letter ("laser energy [pJ]"),
    an abbreviation as it is ("PME [%]")."""
    text = axis_label(key)
    return text if text[1:2].isupper() else text[:1].lower() + text[1:]


# The columns of the fit table: title and tooltip. `fit_column` finds one by its title.
FIT_TABLE_COLUMNS = [
    ("Data", "Fitted to the mean values or to the pooled local points."),
    ("Fit", "Polynomial degree."),
    ("q", ("(R²quadratic / R²linear − 1)·sign(p2): how much the quadratic improves on the straight line, with the "
          "sign of its curvature. The original evaluation script, and development versions of LIME before 0.22, "
          "took the sign of p1, the slope at x = 0.")),
    ("Curvature", "sign(p2) of the quadratic: convex (+1) or concave (−1)."),
    ("n", "Points used."),
    ("Slope at center", ("p′(x̄), the slope of the fit at x̄, the mean x of the points it used, with its error from "
                        "the covariance of the parameters.")),
    ("Curvature at center", ("p″(x̄), the second derivative of the fit at x̄, the mean x of the points it used, with "
                            "its error; 0 for a straight line.")),
    ("R²", "Coefficient of determination; not given for a fit through its points."),
    ("adj. R²", "R² adjusted for the number of parameters: 1 − (1 − R²)(n − 1)/(n − k − 1)."),
    ("χ²/dof", "χ² per degree of freedom of a weighted fit."),
    ("Parameters p0, p1, …", "p0 + p1·x + p2·x² + p3·x³ with their errors (scaled by χ²/dof)."),
    ("Note", ("Why a fit ticked is not given (too few points, or x at too few different values for its degree), "
             "or what a fit through its points does not say.")),
]  # fmt: skip


def fit_column(title: str) -> int:
    """The index of the fit table's column `title` (its first word is enough for the parameters)."""
    for k, (name, _tip) in enumerate(FIT_TABLE_COLUMNS):
        if name == title or name.split()[0] == title:
            return k
    raise KeyError(title)


def parameter_unit(k: int, x_unit: str, y_unit: str) -> str:
    """The unit of p_k in p0 + p1·x + ... : y's unit per x's unit to the k-th."""
    if k == 0 or not x_unit:
        return y_unit
    per = f"({x_unit})" if "/" in x_unit or " " in x_unit else x_unit
    return f"{y_unit or '1'}/{per}{'' if k == 1 else '²³'[k - 2]}"


def _ion_text(mass_number: int, element: str, charge: int) -> str:
    return f"{mass_number}".translate(_SUPERSCRIPT) + element + (f"{charge}+" if charge > 1 else "+").translate(_SUPERSCRIPT)


def ratio_text(key: str) -> str:
    """The legend's name of a charge state pair's series (issue #126): "CSR Al²⁺/Al⁺" for "Al:1",
    the charges as LIME writes them elsewhere (`charge_label`), without isotopes."""
    element, n_low = compare.split_key(key)
    return f"CSR {element}{charge_label(n_low + 1)}/{element}{charge_label(n_low)}"


def field_peaks_text(pair: dict) -> str:
    """The peaks the field of a measurement comes from (`Extracted.settings["pair"]`), high charge
    over low: "²⁷Al²⁺ / ²⁷Al⁺"; several isotopes summed: "¹²¹Sb²⁺ + ¹²³Sb²⁺ / ¹²¹Sb⁺ + ¹²³Sb⁺"."""
    element, n_low, isotopes = pair["element"], int(pair["n_low"]), [int(i) for i in pair["isotopes"]]
    high = " + ".join(_ion_text(i, element, n_low + 1) for i in isotopes)
    low = " + ".join(_ion_text(i, element, n_low) for i in isotopes)
    return f"{high} / {low}"


class _LegendSample(LegendSample):
    """`LegendSample` (markers sized as the plot's, also in an export, the box after the font) that
    also draws the line of a curve -- a fit, with its style and dashes, in an export at the export's
    line width -- and nothing for a curve without a pen (a note such as the peaks of the field)."""

    def paint(self, painter, *args) -> None:
        if not isinstance(self.item, pg.PlotDataItem):
            super().paint(painter, *args)
            return
        pen = QPen(pg.mkPen(self.item.opts.get("pen")))
        if pen.style() == Qt.PenStyle.NoPen:
            return
        if self._export is not None:
            pen.setWidthF(self._export[1])
        painter.setRenderHint(painter.RenderHint.Antialiasing, True)
        painter.setPen(pen)
        rect = self.rect()
        painter.drawLine(QPointF(rect.left() + 1, rect.center().y()), QPointF(rect.right() - 1, rect.center().y()))


THROUGH_POINTS_NOTE = "As many points as parameters: the curve goes through them; no errors, R² or q."


@dataclass
class FitNotGiven:
    """A fit ticked that `compare.poly_fit` does not determine (too few points, too few different x):
    a row of the fit table with the reason instead of numbers."""

    degree: int
    n: int
    weighted: bool
    note: str

    @property
    def name(self) -> str:
        return compare.FIT_NAMES[self.degree]


def _padded(lo: float, hi: float) -> tuple[float, float]:
    span = hi - lo
    margin = VIEW_MARGIN * span if span > 0 else (0.05 * abs(lo) or 0.5)
    return lo - margin, hi + margin


def _icon_for_status(widget: QWidget, status: str):
    style = widget.style()
    if status == cs.FAILED:
        return style.standardIcon(QStyle.StandardPixmap.SP_MessageBoxCritical)
    if status == OUTDATED:
        return style.standardIcon(QStyle.StandardPixmap.SP_BrowserReload)
    return None


# --- workers ------------------------------------------------------------------------------------


@dataclass
class PairScan:
    """The charge state pairs of one range file, its charge states and the compositions of its
    species (for the overlap warnings), or why it could not be read (`error`)."""

    pairs: dict = field(default_factory=dict)  # (element, n_low) -> ChargeStatePair
    states: dict = field(default_factory=dict)
    compositions: frozenset = frozenset()
    error: str | None = None


class PairScanWorker(CancellableBusyThread):
    """Reads range files and finds their charge state pairs off the GUI thread."""

    scanned = Signal(str, object)  # path, PairScan

    def __init__(self, paths: list[str], tolerance: float, parent=None) -> None:
        super().__init__(parent)
        self._paths = list(paths)
        self._tolerance = tolerance

    def run(self) -> None:
        for path in self._paths:
            if self.cancel_event.is_set():
                self.cancelled.emit()
                return
            try:
                ranges = read_rrng(path)
                pairs = {(p.element, p.n_low): p for p in charge_state_pairs(ranges, tolerance=self._tolerance)}
                states = {s.range_index: s for s in range_charge_states(ranges, tolerance=self._tolerance)}
                scan = PairScan(pairs, states, species_compositions(ranges))
            except Exception as exc:  # noqa: BLE001 - shown in the table, not swallowed
                scan = PairScan(error=str(exc))
            self.scanned.emit(path, scan)


@dataclass(frozen=True)
class ExtractJob:
    """One measurement to compute: all of it, or only the pairs `keys` on the grid `edges` of its
    result (their isotopes chosen anew)."""

    id: str
    epos: str
    rrng: str
    keys: tuple[str, ...] | None = None
    edges: tuple | None = None


class MetaExtractWorker(CancellableBusyThread):
    """Reads the measurements one after the other and extracts each (`compare.extract`), or only
    some pairs of it (`compare.extract_fields`); only the result is kept. `step(id, name)` before
    each step, `done(id, result)` (an `Extracted`, or key -> `PairField` for the pairs alone),
    `failed(id, message)`; a cancel ends the measurement in progress and leaves the others as they
    are."""

    step = Signal(str, str)
    done = Signal(str, object)
    failed = Signal(str, str)

    def __init__(self, jobs: list[ExtractJob], settings: compare.ExtractionSettings, parent=None) -> None:
        super().__init__(parent)
        self.jobs = list(jobs)
        self._settings = settings

    def run(self) -> None:
        for job in self.jobs:
            if self.cancel_event.is_set():
                self.cancelled.emit()
                return
            try:
                self.step.emit(job.id, "reading")
                epos = read_epos(job.epos)
                ranges = read_rrng(job.rrng)
                if job.keys is None:
                    result = compare.extract(epos, ranges, self._settings, cancel=self.cancel_event, progress=self._progress(job.id))
                else:
                    result = compare.extract_fields(
                        epos, ranges, self._settings, job.keys, job.edges, cancel=self.cancel_event, progress=self._progress(job.id)
                    )
            except Cancelled:
                self.cancelled.emit()
                return
            except Exception as exc:  # noqa: BLE001 - shown in the table, not swallowed
                self.failed.emit(job.id, str(exc))
                continue
            finally:
                epos = ranges = None  # the dataset goes; only the result is kept
            self.done.emit(job.id, result)

    def _progress(self, job_id: str):
        def progress(name: str) -> None:
            self.step.emit(job_id, name)

        return progress


# --- the view -----------------------------------------------------------------------------------


class MetaAnalysisView(QWidget):
    """The meta analysis page (module docstring). One instance; it keeps its state while another
    page is shown."""

    EXPORT_VIEW_TITLE = EXPORT_VIEW_TITLE

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._session = cs.Session(compare.ExtractionSettings())
        self._selected: list[str] = []  # the pairs shown (keys), in the order of `available_pairs`
        self._selection_made = False  # by hand or a session: no proposal then
        self._custom: dict[str, tuple[int, ...]] = {}  # pairs whose isotopes are chosen by hand
        self._scans: dict[str, PairScan] = {}
        self._scan_worker: PairScanWorker | None = None
        self._worker: MetaExtractWorker | None = None
        self._running: dict[str, str] = {}  # id -> step of the measurement being computed
        self._job_count = 0
        self._jobs_done = 0
        self._filling = False
        self._session_path: Path | None = None
        # (data, pair, fit) of every fit ticked; a fit that is not determined as a `FitNotGiven`
        self._fits: list[tuple[str, str | None, compare.PolyFit | FitNotGiven]] = []
        self._q: dict[str, float] = {}
        self._extent = (np.empty(0), np.empty(0))  # x and y of every point shown (`view_all`)
        self._curve_points = (np.empty(0), np.empty(0))  # samples of the fit curves (`_place_legend`)
        self._color_fallback = False  # colored by a quantity no measurement has

        self._explanation_label = CollapsibleExplanation(SUMMARY, DETAILS)
        self._explanation_label.set_code_reference("Meta analysis")
        self._error_banner = ErrorBanner()

        # -- actions
        self._add_button = QPushButton("Add measurements…")
        self._add_button.setToolTip("Add .epos files as rows of the table. Each is read only when it is computed.")
        self._add_button.clicked.connect(self._on_add)
        self._remove_button = QPushButton("Remove")
        self._remove_button.setToolTip("Remove the selected rows (their results too).")
        self._remove_button.clicked.connect(self._on_remove)
        self._range_button = QPushButton("Range file…")
        self._range_button.setToolTip("Choose the range file of the selected rows.")
        self._range_button.clicked.connect(self._on_choose_range)
        self._range_all_button = QPushButton("Range file for all")
        self._range_all_button.setToolTip("Give every row the range file of the selected row (\"apply to all\").")
        self._range_all_button.clicked.connect(self._on_range_for_all)
        self._compute_button = QPushButton("Compute")
        self._compute_button.setToolTip(
            "Compute every row that is pending, failed or outdated, one measurement after the other. Each file is "
            "read, reduced to its result and dropped again."
        )
        self._compute_button.clicked.connect(self._on_compute)
        self._cancel_button = QPushButton("Cancel")
        self._cancel_button.setToolTip("Stop computing. The measurement in progress stays as it was; finished ones keep their results.")
        self._cancel_button.clicked.connect(self.cancel)
        self._cancel_button.setEnabled(False)
        self._progress = QProgressBar()
        self._progress.setTextVisible(True)
        self._progress.setVisible(False)
        self._progress.setMaximumWidth(260)
        self._open_button = QPushButton("Open session…")
        self._open_button.setToolTip("Open a saved meta analysis (.limecompare): measurements, metadata, results and plot choices.")
        self._open_button.clicked.connect(self._on_open)
        self._save_button = QPushButton("Save session…")
        self._save_button.setToolTip(
            "Save the measurements, their metadata and results and the plot's choices as a .limecompare file "
            "(no dataset is stored; the files are referred to by their paths, also relative to the session file)."
        )
        self._save_button.clicked.connect(self._on_save)
        self._export_table_button = QPushButton("Export table…")
        self._export_table_button.setToolTip("The table of measurements with every mean value and its error, as CSV.")
        self._export_table_button.clicked.connect(self._on_export_table)
        actions = QHBoxLayout()
        for widget in (self._add_button, self._remove_button, self._range_button, self._range_all_button,
                       self._compute_button, self._cancel_button, self._progress, self._open_button, self._save_button,
                       self._export_table_button):  # fmt: skip
            actions.addWidget(widget)
        actions.addStretch(1)

        # -- settings common to all measurements
        self._pairs_menu = QMenu(self)
        self._pairs_menu.setToolTipsVisible(True)
        self._pairs_button = QPushButton()  # with a menu: the arrow beside the text, not over it
        self._pairs_button.setText("none")
        self._pairs_button.setMenu(self._pairs_menu)
        self._pairs_button.setToolTip(
            "The charge state pairs whose field is shown, several at once: the pairs found in the range files (a warning "
            "sign: an overlap in one of them). The field of every pair is computed, so choosing others needs no computing. "
            "Each pair shown is a series of its own where field or CSR is on an axis: its own marker shape, outline color "
            "and fits."
        )
        self._pair_combo = QComboBox()
        self._pair_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._pair_combo.setToolTip("The pair whose isotopes are set beside, the same for every measurement.")
        self._pair_combo.currentIndexChanged.connect(self._on_isotope_pair_changed)
        self._proposed_check = QCheckBox("Proposed isotopes")
        self._proposed_check.setChecked(True)
        self._proposed_check.setToolTip(
            "The isotopes the Field tab proposes for each range file: those with the fewest overlapping ions. "
            "Untick to choose the isotopes of this pair yourself, the same for every measurement; then only this pair "
            "is computed again."
        )
        self._proposed_check.toggled.connect(self._on_isotopes_changed)
        self._isotope_box = QWidget()
        self._isotope_layout = QHBoxLayout(self._isotope_box)
        self._isotope_layout.setContentsMargins(0, 0, 0, 0)
        self._isotope_checks: dict[int, QCheckBox] = {}
        self._pixel_spin = DoubleSpinBox()
        self._pixel_spin.setRange(0.5, 100.0)
        self._pixel_spin.setDecimals(1)
        self._pixel_spin.setSingleStep(0.5)
        self._pixel_spin.setSuffix(" nm")
        self._pixel_spin.setValue(compare.DEFAULT_PIXEL_SIZE)
        self._pixel_spin.setToolTip(
            "Size of the square pixels of the local values, on the projection chosen under \"View\" (the top view x–y, "
            "or a side view). The same for every measurement; 5 nm is the Field tab's default for a projection. A change "
            "needs computing again."
        )
        self._pixel_spin.valueChanged.connect(self._on_extraction_setting_changed)
        defaults = compare.MinCounts()
        self._min_field_spin = self._count_spin(defaults.field, "Smallest number of ions of both charge states in a pixel for a local field.")
        self._min_pme_spin = self._count_spin(defaults.pme, "Smallest number of ions in a pixel for a local PME.")
        self._min_pmi_spin = self._count_spin(defaults.pmi, "Smallest number of ranged ions in a pixel for a local PMI.")
        self._min_composition_spin = self._count_spin(
            defaults.composition, "Smallest number of ranged ions in a pixel for a local atom fraction."
        )
        # The projection of the local values (issue #126): the controls of the Field and 3D volume tabs
        self._projection = ProjectionControl(self)
        self._projection.view_combo.setToolTip(
            self._projection.view_combo.toolTip() + " The local values of the meta analysis are the pixels of this view, "
            "as the Field tab and the 3D volume tab's 2D map show them. A change needs computing again."
        )
        self._projection.changed.connect(self._on_extraction_setting_changed)
        settings_row = QHBoxLayout()
        for widget in (QLabel("Pairs:"), self._pairs_button, QLabel("Isotopes of:"), self._pair_combo, self._proposed_check,
                       self._isotope_box, QLabel("Pixel size:"), self._pixel_spin):  # fmt: skip
            settings_row.addWidget(widget)
        self._projection.add_to(settings_row)
        for widget in (QLabel("Minimum per pixel, field:"), self._min_field_spin, QLabel("PME:"), self._min_pme_spin,
                       QLabel("PMI:"), self._min_pmi_spin, QLabel("Atom fraction:"), self._min_composition_spin):  # fmt: skip
            settings_row.addWidget(widget)

        # -- table
        self._table = QTableWidget(0, len(COLUMNS))
        install_table_copy(self._table)  # Ctrl+C / Copy: the selected cells as text (issue #118)
        self._table.setHorizontalHeaderLabels([c[1] for c in COLUMNS])
        for k, (_key, _title, tip) in enumerate(COLUMNS):
            self._table.horizontalHeaderItem(k).setToolTip(tip)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.verticalHeader().setVisible(False)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self._table.setMinimumHeight(60)
        self._table.itemChanged.connect(self._on_item_changed)
        self._table.cellDoubleClicked.connect(self._on_cell_double_clicked)
        self._table.itemSelectionChanged.connect(self._update_buttons)

        # -- plot controls
        self._x_combo = self._quantity_combo("Quantity on the x axis.")
        self._y_combo = self._quantity_combo("Quantity on the y axis.")
        self._x_combo.setCurrentIndex(self._x_combo.findData("field"))
        self._y_combo.setCurrentIndex(self._y_combo.findData("pme"))
        self._error_bars_check = QCheckBox("Error bars")
        self._error_bars_check.setChecked(True)
        self._error_bars_check.setToolTip("The errors over events of both axes (metadata have none).")
        self._caps_check = QCheckBox("Caps")
        self._caps_check.setToolTip("Short crossbars at the ends of the error bars, on screen and in an export alike.")
        self._clouds_check = QCheckBox("Local points")
        self._clouds_check.setChecked(True)
        self._clouds_check.setToolTip(
            "Field, PME, PMI and atom fraction of every pixel of each measurement as a point cloud in its color, more "
            "transparent the more points it has. Only where both axes have local values."
        )
        self._cloud_color_combo = QComboBox()
        self._cloud_color_combo.addItem("per measurement", userData=LOCAL_COLOR_MEASUREMENT)
        self._cloud_color_combo.addItem("per series", userData=LOCAL_COLOR_SERIES)
        self._cloud_color_combo.setToolTip(
            "The color of the local points with several pairs shown: that of their measurement (the fill of its "
            "mean value), or that of their pair's series (the outline of its markers and its fits). With one pair "
            "the points always take the measurement's color."
        )
        self._color_check = QCheckBox("Color by:")
        self._color_check.setChecked(True)
        self._color_check.setToolTip(
            "Color the measurements, and their local points, by a numeric quantity, with a color bar; measurements "
            "without a value are gray (if none has one, each gets its own color). Unticked: a fixed color and marker "
            "per measurement."
        )
        self._color_combo = QComboBox()
        self._color_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        for key, q in compare.QUANTITIES.items():
            self._color_combo.addItem(q.label, userData=key)
        self._color_combo.setCurrentIndex(self._color_combo.findData("laser_energy_pJ"))
        self._color_combo.setToolTip("The quantity the colors follow.")
        self._colormap_combo = QComboBox()
        self._colormap_combo.addItems(META_COLORMAPS)
        self._colormap_combo.setCurrentText(DEFAULT_COLORMAP)
        self._colormap_combo.setToolTip("Color scale; \"managua\" is the diverging scale of the earlier evaluation script.")
        self._reverse_check = QCheckBox("Reverse")
        self._reverse_check.setToolTip("Run the color scale the other way round.")
        self._fit_checks = {degree: QCheckBox(compare.FIT_NAMES[degree]) for degree in (1, 2, 3)}
        for degree, check in self._fit_checks.items():
            check.setToolTip(f"Fit a {compare.FIT_NAMES[degree]} polynomial to the mean values (and to the local points, if ticked).")
        self._fit_checks[1].setChecked(True)
        self._element_combo = QComboBox()
        self._element_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._element_combo.setToolTip(
            "The element of \"Atom fraction (decomposed)\" on an axis or as the color: the elements of the measurements' "
            "range files."
        )
        self._wanted_element: str | None = None  # of a session, until a result has it
        self._legend_combo = QComboBox()
        self._legend_combo.addItem("inside", userData=LEGEND_INSIDE)
        self._legend_combo.addItem("outside", userData=LEGEND_OUTSIDE)
        self._legend_combo.setToolTip(
            "Inside: in a corner of the plot without a point (the y axis grows at the top if no corner is free). "
            "Outside: beside the plot, or below it where beside would leave the plot too narrow. A legend too "
            "large to stand inside without covering data is placed as outside. An export places the legend by "
            "the same rules at its own size."
        )
        self._legend_combo.currentIndexChanged.connect(self._on_legend_changed)
        self._fit_clouds_check = QCheckBox("Also to local points")
        self._fit_clouds_check.setToolTip(
            "Also fit the pooled local points of all measurements (unweighted). That mixes the scatter within a "
            "measurement with the scatter between measurements."
        )
        self._weighted_check = QCheckBox("Weighted")
        self._weighted_check.setToolTip(
            "Weight the fits to the means with 1/σ² of their y errors; the parameter errors are scaled by χ²/dof. "
            "Unticked (the default): unweighted."
        )
        # Another quantity on an axis, or the clouds shown or not: the plot shows every point again
        # (`view_all`); the other choices keep the range, which may be zoomed on purpose.
        for widget in (self._x_combo, self._y_combo, self._element_combo):
            widget.currentIndexChanged.connect(self._on_axes_changed)
        self._clouds_check.toggled.connect(self._on_axes_changed)
        for widget in (self._color_combo, self._colormap_combo, self._cloud_color_combo):
            widget.currentIndexChanged.connect(self._replot)
        for widget in (self._error_bars_check, self._caps_check, self._color_check, self._reverse_check,
                       self._fit_clouds_check, self._weighted_check, *self._fit_checks.values()):  # fmt: skip
            widget.toggled.connect(self._replot)
        for spin in (self._min_field_spin, self._min_pme_spin, self._min_pmi_spin, self._min_composition_spin):
            spin.valueChanged.connect(self._on_min_counts_changed)
        plot_row = QHBoxLayout()
        self._cloud_color_label = QLabel("Local point color:")
        for widget in (QLabel("x:"), self._x_combo, QLabel("y:"), self._y_combo, QLabel("Element:"), self._element_combo,
                       self._error_bars_check, self._caps_check, self._clouds_check, self._cloud_color_label,
                       self._cloud_color_combo, self._color_check, self._color_combo,
                       QLabel("Color scale:"), self._colormap_combo, self._reverse_check, QLabel("Legend:"),
                       self._legend_combo):  # fmt: skip
            plot_row.addWidget(widget)
        fit_row = QHBoxLayout()
        fit_row.addWidget(QLabel("Fits:"))
        for check in self._fit_checks.values():
            fit_row.addWidget(check)
        for widget in (self._fit_clouds_check, self._weighted_check):
            fit_row.addWidget(widget)

        # -- plot
        self._plot = pg.PlotWidget()
        self._plot.setMinimumSize(200, 150)
        for name in ("bottom", "left"):
            self._plot.getAxis(name).enableAutoSIPrefix(False)
        self._legend = self._plot.addLegend(offset=(10, 10), sampleType=_LegendSample)
        self._legend_margins = self._legend.layout.getContentsMargins()
        self._legend_row_spacing = self._legend.layout.verticalSpacing()
        # The room of a legend outside, in a column of the plot's layout right of everything else
        self._legend_room = pg.GraphicsWidget()
        self._legend_room.setMinimumHeight(0)
        self._legend_room_shown = False
        self._legend_room_spec: tuple[bool, float] | None = None  # (below the plot, its width or height)
        self._legend_cut = False  # a legend below that does not fit and is cut off
        self._legend_anchor = ((0, 0), (0, 0), (LEGEND_OFFSET, LEGEND_OFFSET))
        # A resized plot places the legend again (a timer of the view's own, not `QTimer.singleShot`)
        self._legend_timer = QTimer(self)
        self._legend_timer.setSingleShot(True)
        self._legend_timer.timeout.connect(self._on_plot_resized)
        self._plot.installEventFilter(self)
        # Room above the plot for the label of a tick at its top edge
        self._plot.getPlotItem().setContentsMargins(0, TOP_MARGIN, 0, 0)
        # pyqtgraph's "View All" (context menu) and "A" button would show its own bounds: the legend's
        # room and the y axis of PME and PMI are `view_all`'s
        plot_item = self._plot.getPlotItem()
        plot_item.getViewBox().menu.viewAll.triggered.disconnect()
        plot_item.getViewBox().menu.viewAll.triggered.connect(self._on_view_all)
        plot_item.autoBtn.clicked.disconnect()
        plot_item.autoBtn.clicked.connect(self._on_view_all)
        self._color_bar = RangeColorBarItem(colorMap=get_colormap(DEFAULT_COLORMAP), colorMapMenu=False)
        for handle in self._color_bar.handles:  # a legend of the colors here, not a control of levels
            handle.setVisible(False)
        self._color_bar_shown = False
        self._hint = QLabel()
        self._hint.setWordWrap(True)

        # -- fit results
        # q and the curvature right after the data and the fit, so that they show without scrolling in a
        # window 1400 px wide; the parameters, the widest column, last but one (issue #128).
        self._fit_table = _FitTable()
        install_table_copy(self._fit_table)  # Ctrl+C / Copy: the selected cells as text (issue #118)
        self._fit_table.setHorizontalHeaderLabels([title for title, _tip in FIT_TABLE_COLUMNS])
        tips = [tip for _title, tip in FIT_TABLE_COLUMNS]
        for k, tip in enumerate(tips):
            self._fit_table.horizontalHeaderItem(k).setToolTip(tip)
        self._fit_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._fit_table.verticalHeader().setVisible(False)
        self._fit_table.setMinimumHeight(40)
        self._export_fits_button = QPushButton("Export fit parameters…")
        self._export_fits_button.setToolTip("The fit results of the table below the plot, as CSV.")
        self._export_fits_button.clicked.connect(self._on_export_fits)

        # -- remembered settings
        self._view_settings = ViewSettings(self)
        for key, widget in (
            ("x", self._x_combo), ("y", self._y_combo), ("error_bars", self._error_bars_check),
            ("error_bar_caps", self._caps_check), ("local_points_color", self._cloud_color_combo),
            ("local_points", self._clouds_check), ("color_by_on", self._color_check), ("color_by", self._color_combo),
            ("colormap", self._colormap_combo), ("reverse_colormap", self._reverse_check),
            ("fit_linear", self._fit_checks[1]), ("fit_quadratic", self._fit_checks[2]), ("fit_cubic", self._fit_checks[3]),
            ("fit_local_points", self._fit_clouds_check), ("weighted", self._weighted_check),
            ("pixel_size", self._pixel_spin), ("min_occupancy_field", self._min_field_spin),
            ("min_occupancy_pme", self._min_pme_spin), ("min_occupancy_pmi", self._min_pmi_spin),
            ("min_occupancy_composition", self._min_composition_spin), ("legend_position", self._legend_combo),
        ):  # fmt: skip
            self._view_settings.add_control(key, widget)
        self._projection.register(self._view_settings)
        settings_row.addWidget(self._view_settings.reset_button())
        settings_row.addStretch(1)
        plot_row.addStretch(1)
        fit_row.addStretch(1)
        fit_row.addWidget(self._export_fits_button)

        # -- layout: the table above; below it the plot, and beside the plot its controls with the fit results
        top = QWidget()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.addWidget(self._table)
        plot_box = QWidget()
        plot_layout = QVBoxLayout(plot_box)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.addWidget(self._plot, 1)
        plot_layout.addWidget(self._hint)
        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.addWidget(wrap_controls_row(plot_row, fit_row))
        side_layout.addWidget(QLabel("Fit results:"))
        side_layout.addWidget(self._fit_table, 1)
        self._plot_splitter = panel_splitter(QSplitter(Qt.Orientation.Horizontal))
        self._plot_splitter.addWidget(plot_box)
        self._plot_splitter.addWidget(side)
        self._plot_splitter.setStretchFactor(0, 3)
        self._plot_splitter.setStretchFactor(1, 2)
        self._splitter = panel_splitter(QSplitter(Qt.Orientation.Vertical))
        self._splitter.addWidget(top)
        self._splitter.addWidget(self._plot_splitter)
        self._splitter.setStretchFactor(0, 1)
        self._splitter.setStretchFactor(1, 4)
        # Below the explanation everything scrolls: the table, plot, controls and fit results ask for
        # more height than a page may add to the main window's minimum (a view's
        # minimum size is the main window's minimum size); on a large window it all fits unscrolled.
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.addWidget(self._error_banner)
        content_layout.addWidget(wrap_controls_row(actions, settings_row))
        content_layout.addWidget(self._splitter, 1)
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidget(content)
        self._scroll.setMinimumSize(200, 120)
        layout = page_layout(self)
        layout.addWidget(self._explanation_label)
        layout.addWidget(self._scroll, 1)

        # In an export the legend has the export's size: its corner is chosen again (`after_layout`)
        register_plot(self, self._plot, "Meta analysis", restyle=self._apply_theme, after_layout=self._place_legend,
                      save_layout=self._save_legend_layout, warning=self._export_warning)  # fmt: skip
        on_theme_changed(self._apply_theme)
        self._apply_theme()
        self._view_settings.restore()
        self._update_buttons()
        self._replot()
        self.view_all()

    def eventFilter(self, watched, event) -> bool:
        if watched is self._plot and event.type() == QEvent.Type.Resize:
            self._legend_timer.start()
        return super().eventFilter(watched, event)

    # --- small builders -----------------------------------------------------------------------

    def _count_spin(self, value: int, tip: str) -> SpinBox:
        spin = SpinBox()
        spin.setRange(1, 10_000_000)
        spin.setValue(value)
        spin.setToolTip(tip + " Applies at once, no computing needed.")
        return spin

    def _quantity_combo(self, tip: str) -> QComboBox:
        combo = QComboBox()
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        for key, q in compare.QUANTITIES.items():
            combo.addItem(q.label, userData=key)
        combo.setToolTip(
            tip + " Field, PME, PMI and the atom fraction also have local values per pixel. \"Atom fraction (decomposed)\": "
            "the share of the element chosen under \"Element\" in the atoms of the ranged ions, every molecular ion split "
            "into its atoms (the Composition tab's atom fractions), in at.%."
        )
        return combo

    # --- the model ----------------------------------------------------------------------------

    @property
    def session(self) -> cs.Session:
        """The session as it stands, with the current settings and plot choices."""
        self._session.settings = self.extraction_settings()
        self._session.min_counts = self.min_counts()
        self._session.view = self.plot_choices()
        return self._session

    def extraction_settings(self) -> compare.ExtractionSettings:
        return compare.ExtractionSettings(
            round(self._pixel_spin.value(), 6), isotopes=tuple(sorted(self._custom.items())),
            projection=self._projection.projection(),
        )  # fmt: skip

    def min_counts(self) -> compare.MinCounts:
        return compare.MinCounts(
            self._min_field_spin.value(), self._min_pme_spin.value(), self._min_pmi_spin.value(),
            self._min_composition_spin.value(),
        )  # fmt: skip

    def plot_choices(self) -> dict:
        return {
            "x": self._x_combo.currentData(), "y": self._y_combo.currentData(),
            "error_bars": self._error_bars_check.isChecked(), "local_points": self._clouds_check.isChecked(),
            "error_bar_caps": self._caps_check.isChecked(), "local_points_color": self._cloud_color_combo.currentData(),
            "color_by_on": self._color_check.isChecked(), "color_by": self._color_combo.currentData(),
            "colormap": self._colormap_combo.currentText(), "reverse_colormap": self._reverse_check.isChecked(),
            "fits": [d for d, c in self._fit_checks.items() if c.isChecked()],
            "fit_local_points": self._fit_clouds_check.isChecked(), "weighted": self._weighted_check.isChecked(),
            "pairs": list(self._selected), "element": self._element_combo.currentText() or self._wanted_element,
            "legend": self._legend_combo.currentData(),
        }  # fmt: skip

    def measurements(self) -> list[cs.Measurement]:
        return list(self._session.measurements)

    def status(self, m: cs.Measurement) -> str:
        """pending, done, failed or outdated (a result computed with another pixel size or
        projection; a result of before issue #126 was computed with the top view)."""
        if m.id in self._running:
            return self._running[m.id]
        if m.result is not None:
            current = self.extraction_settings()
            used = m.result.settings
            if (used.get("pixel_size"), used.get("tolerance"), used.get("projection_view", "top"),
                    float(used.get("projection_theta", 0.0))) != (current.pixel_size, current.tolerance,
                                                                  current.projection.view, current.projection.theta):  # fmt: skip
                return OUTDATED
        return m.status

    def lacks_atoms(self, m: cs.Measurement) -> bool:
        """A result without local atoms (computed before LIME had them, a session of version 2):
        "Compute" computes it again."""
        return self.status(m) == cs.DONE and m.result.maps.atoms is None

    def pair_status(self, m: cs.Measurement, key: str) -> str:
        """The field of the pair `key` of a measurement that is done: done (with the isotopes chosen
        now), outdated (with other isotopes, or not at all though its range file has the pair: a
        session of version 1), failed (nothing left on the chosen isotopes) or missing (the range
        file has no such pair). The measurement's own status if it is not done."""
        status = self.status(m)
        if status != cs.DONE:
            return status
        kept = m.result.fields.get(key)
        if kept is None:
            scan = self._scans.get(m.rrng.path) if m.rrng is not None else None
            has = scan is not None and not scan.error and compare.split_key(key) in scan.pairs
            return OUTDATED if has else MISSING
        if kept.requested != self._custom.get(key):
            return OUTDATED
        return cs.FAILED if kept.error else cs.DONE

    def _outdated_pairs(self, m: cs.Measurement) -> list[str]:
        """The pairs of a measurement that is done to compute again (any, shown or not)."""
        if self.status(m) != cs.DONE:
            return []
        keys = dict.fromkeys(m.result.fields)
        scan = self._scans.get(m.rrng.path) if m.rrng is not None else None
        if scan is not None and not scan.error:
            keys.update(dict.fromkeys(compare.pair_key(*k) for k in scan.pairs))
        return [k for k in keys if self.pair_status(m, k) == OUTDATED]

    def available_pairs(self) -> list[str]:
        """Every pair of the range files scanned (keys, sorted)."""
        found = set()
        for path in self._range_paths():
            scan = self._scans.get(path)
            if scan is not None and not scan.error:
                found.update(compare.pair_key(*k) for k in scan.pairs)
        return sorted(found)

    def selected_pairs(self) -> list[str]:
        return list(self._selected)

    def set_pairs(self, keys) -> None:
        """Show the pairs `keys`: nothing is computed."""
        self._selected = list(dict.fromkeys(keys))
        self._selection_made = True
        self._fill_pairs()
        self._refresh_all()

    def set_isotopes(self, key: str, isotopes) -> None:
        """The isotopes of the pair `key`, the same for every measurement; None: those proposed per
        range file. That pair's field is outdated where it was computed with others."""
        if isotopes is None:
            self._custom.pop(key, None)
        else:
            self._custom[key] = tuple(sorted(int(i) for i in isotopes))
        if self._pair_combo.currentData() == key:
            self._fill_isotopes(rebuild=True)
        self._refresh_all()

    def is_computing(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def add_measurements(self, epos_paths, rrng_path: str | None = None) -> None:
        """Add rows for `epos_paths` (with `rrng_path` as their range file, if given)."""
        rrng = cs.FileRef.of(rrng_path, with_hash=True) if rrng_path else None
        for path in epos_paths:
            self._session.measurements.append(cs.Measurement.new(cs.FileRef.of(path), rrng))
        self._refresh_all()
        self._scan_ranges()

    def set_range_file(self, rows, rrng_path: str) -> None:
        ref = cs.FileRef.of(rrng_path, with_hash=True)
        for row in rows:
            m = self._session.measurements[row]
            if m.rrng is None or m.rrng.path != ref.path or m.rrng.sha256 != ref.sha256:
                m.rrng, m.result, m.failure = ref, None, None
        self._refresh_all()
        self._scan_ranges()

    def remove_rows(self, rows) -> None:
        for row in sorted(set(rows), reverse=True):
            del self._session.measurements[row]
        self._refresh_all()

    def set_metadata(self, row: int, key: str, value) -> None:
        self._session.measurements[row].metadata[key] = value
        self._refresh_all()

    # --- range files and pairs ------------------------------------------------------------------

    def _range_paths(self) -> list[str]:
        return list(dict.fromkeys(m.rrng.path for m in self._session.measurements if m.rrng is not None))

    def _scan_ranges(self) -> None:
        missing = [p for p in self._range_paths() if p not in self._scans]
        if not missing or (self._scan_worker is not None and self._scan_worker.isRunning()):
            self._fill_pairs()
            return
        self._scan_worker = PairScanWorker(missing, self.extraction_settings().tolerance, self)
        self._scan_worker.scanned.connect(self._on_scanned)
        self._scan_worker.finished.connect(self._on_scan_finished)
        self._scan_worker.start()
        self._fill_pairs()

    def _on_scanned(self, path: str, scan: PairScan) -> None:
        self._scans[path] = scan
        self._fill_pairs()
        self._refresh_all()

    def _on_scan_finished(self) -> None:
        if any(p not in self._scans for p in self._range_paths()):
            self._scan_ranges()

    def wait_for_pairs(self) -> None:
        """Block until the pair scan has finished (tests, scripts)."""
        if self._scan_worker is not None:
            self._scan_worker.wait()

    def _fill_pairs(self) -> None:
        """The menu of pairs (every pair of every range file scanned, those shown ticked) and the
        pairs of the isotope editor; without a choice yet, the first pair without an overlap
        warning is shown (the Field tab's proposal)."""
        found = self.available_pairs()
        if not self._selection_made and not self._selected and found:
            clean = [k for k in found if not any(self._pair_warning(k, path) for path in self._range_paths())]
            self._selected = [clean[0] if clean else found[0]]
        self._pairs_menu.clear()
        warning_icon = self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxWarning)
        for key in found:
            action = self._pairs_menu.addAction(compare.pair_label(key))
            action.setCheckable(True)
            action.setChecked(key in self._selected)
            action.setData(key)
            if any(self._pair_warning(key, path) for path in self._range_paths()):
                action.setIcon(warning_icon)
                action.setToolTip("Another ion of a range file lies on a peak of this pair (details in the Pairs column).")
            action.toggled.connect(self._on_pair_toggled)
        self._pairs_button.setText(", ".join(compare.pair_label(k) for k in self._selected) or "none")
        current = self._pair_combo.currentData()
        self._pair_combo.blockSignals(True)
        try:
            self._pair_combo.clear()
            for key in found:
                self._pair_combo.addItem(compare.pair_label(key), userData=key)
            wanted = current if current in found else (self._selected[0] if self._selected else None)
            index = self._pair_combo.findData(wanted) if wanted else -1
            self._pair_combo.setCurrentIndex(index if index >= 0 else (0 if found else -1))
        finally:
            self._pair_combo.blockSignals(False)
        self._fill_isotopes(rebuild=self._pair_combo.currentData() != current)

    def _pair_warning(self, key: str, path: str) -> bool:
        scan = self._scans.get(path)
        pair = None if scan is None or scan.error else scan.pairs.get(compare.split_key(key))
        return pair is not None and has_warning(pair, scan.compositions)

    def _fill_isotopes(self, rebuild: bool = False) -> None:
        """The isotope boxes of the pair in "Isotopes of": all isotopes of that pair in the range
        files, ticked as chosen (all while the proposed ones apply, then not editable)."""
        key = self._pair_combo.currentData()
        isotopes = set()
        for path in self._range_paths():
            scan = self._scans.get(path)
            pair = None if scan is None or scan.error or not key else scan.pairs.get(compare.split_key(key))
            if pair is not None:
                isotopes.update(pair.isotopes)
        chosen = self._custom.get(key) if key else None
        self._proposed_check.blockSignals(True)
        self._proposed_check.setChecked(chosen is None)
        self._proposed_check.setEnabled(bool(key) and not self.is_computing())
        self._proposed_check.blockSignals(False)
        if rebuild or set(self._isotope_checks) != isotopes:
            for check in self._isotope_checks.values():
                self._isotope_layout.removeWidget(check)
                check.deleteLater()
            self._isotope_checks = {}
            for isotope in sorted(isotopes):
                check = QCheckBox(isotope_label(isotope, compare.split_key(key)[0]), self._isotope_box)
                check.setToolTip("Use this isotope in both charge states (a range holding another isotope is left out).")
                check.toggled.connect(self._on_isotopes_changed)
                self._isotope_layout.addWidget(check)
                self._isotope_checks[isotope] = check
        for isotope, check in self._isotope_checks.items():
            check.blockSignals(True)
            check.setChecked(chosen is None or isotope in chosen)
            check.setEnabled(chosen is not None)
            check.blockSignals(False)

    def _row_pairs(self, m: cs.Measurement) -> tuple[list[tuple[str, ChargeStatePair | None]], PairScan | None]:
        """The pairs shown as found in the row's range file, restricted to their isotopes (None: not
        in this file, or nothing left on the chosen isotopes), and the scan of that file."""
        if m.rrng is None:
            return [], None
        scan = self._scans.get(m.rrng.path)
        if scan is None or scan.error:
            return [], scan
        rows = []
        for key in self._selected:
            pair = scan.pairs.get(compare.split_key(key))
            if pair is None:
                rows.append((key, None))
                continue
            chosen = self._custom.get(key)
            isotopes = chosen if chosen is not None else suggested_isotopes(pair, scan.states)
            rows.append((key, restrict_pair(pair, scan.states, isotopes)))
        return rows, scan

    # --- reactions ------------------------------------------------------------------------------

    def _on_pair_toggled(self, _checked: bool = False) -> None:
        """A pair ticked or unticked in the menu (a bound method: the action is the sender)."""
        self._selected = [a.data() for a in self._pairs_menu.actions() if a.isChecked()]
        self._selection_made = True
        self._pairs_button.setText(", ".join(compare.pair_label(k) for k in self._selected) or "none")
        self._refresh_all()

    def _on_isotope_pair_changed(self, _index: int = 0) -> None:
        self._fill_isotopes(rebuild=True)

    def _on_isotopes_changed(self, _checked: bool = False) -> None:
        key = self._pair_combo.currentData()
        if not key:
            return
        if self._proposed_check.isChecked():
            self._custom.pop(key, None)
        else:
            self._custom[key] = tuple(sorted(i for i, check in self._isotope_checks.items() if check.isChecked()))
        self._fill_isotopes()
        self._on_extraction_setting_changed()

    def _on_extraction_setting_changed(self, *_args) -> None:
        self._refresh_all()

    def _on_min_counts_changed(self, *_args) -> None:
        self._replot()

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._filling:
            return
        key = COLUMN_KEYS[item.column()]
        if key not in cs.METADATA_KEYS:
            return
        m = self._session.measurements[item.row()]
        text = item.text()
        if key in cs.NUMERIC_METADATA:
            try:
                value = _plain_float(text)
            except ValueError:
                self._error_banner.show_error("Not a number", f"{text!r} is not a number; {key} of {m.label} is left as it was.")
                self._refresh_all()
                return
        else:
            value = text.strip() or None
        self._error_banner.clear()
        m.metadata[key] = value
        self._refresh_all()

    def _on_cell_double_clicked(self, row: int, column: int) -> None:
        if COLUMN_KEYS[column] == "rrng":
            self._table.selectRow(row)
            self._on_choose_range()

    def _selected_rows(self) -> list[int]:
        return sorted({index.row() for index in self._table.selectionModel().selectedRows()})

    def _update_buttons(self) -> None:
        rows = self._selected_rows()
        computing = self.is_computing()
        self._remove_button.setEnabled(bool(rows) and not computing)
        self._range_button.setEnabled(bool(rows) and not computing)
        self._range_all_button.setEnabled(
            len(rows) == 1 and not computing and self._session.measurements[rows[0]].rrng is not None
        )
        todo = [m for m in self._session.measurements
                if self.status(m) != cs.DONE or self._outdated_pairs(m) or self.lacks_atoms(m)]  # fmt: skip
        self._compute_button.setEnabled(bool(todo) and not computing)
        self._cancel_button.setEnabled(computing)
        self._add_button.setEnabled(not computing)
        self._open_button.setEnabled(not computing)
        for widget in (self._pair_combo, self._isotope_box, self._pixel_spin):
            widget.setEnabled(not computing)
        self._projection.set_enabled(not computing)
        self._proposed_check.setEnabled(not computing and bool(self._pair_combo.currentData()))

    def _folder(self) -> str:
        return str(make_settings().value(LAST_FOLDER_KEY, "") or "")

    def _remember_folder(self, path: str) -> None:
        settings = make_settings()
        settings.setValue(LAST_FOLDER_KEY, str(Path(path).parent))
        settings.sync()

    def _on_add(self, _checked: bool = False) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self.window(), "Add measurements", self._folder(), EPOS_FILES)
        if paths:
            self._remember_folder(paths[0])
            self.add_measurements(paths)

    def _on_remove(self, _checked: bool = False) -> None:
        self.remove_rows(self._selected_rows())

    def _on_choose_range(self, _checked: bool = False) -> None:
        rows = self._selected_rows()
        if not rows:
            return
        path, _ = QFileDialog.getOpenFileName(self.window(), "Range file", self._folder(), RANGE_FILES)
        if path:
            self._remember_folder(path)
            self.set_range_file(rows, path)

    def _on_range_for_all(self, _checked: bool = False) -> None:
        rows = self._selected_rows()
        if len(rows) == 1 and self._session.measurements[rows[0]].rrng is not None:
            self.set_range_file(range(len(self._session.measurements)), self._session.measurements[rows[0]].rrng.path)

    # --- computing ------------------------------------------------------------------------------

    def _on_compute(self, _checked: bool = False) -> None:
        self.compute()

    def compute(self) -> None:
        """Start computing every row that is not done (pending, failed, outdated), and of the rows
        that are done the pairs computed with other isotopes (only those)."""
        if self.is_computing():
            return
        jobs = []
        for m in self._session.measurements:
            if self.lacks_atoms(m) and m.rrng is not None:
                jobs.append(ExtractJob(m.id, m.epos.path, m.rrng.path))
                continue
            if self.status(m) == cs.DONE:
                keys = self._outdated_pairs(m)
                if keys and m.rrng is not None:
                    edges = (m.result.maps.h_edges, m.result.maps.v_edges)
                    jobs.append(ExtractJob(m.id, m.epos.path, m.rrng.path, tuple(keys), edges))
                continue
            if m.rrng is None:
                m.failure = "No range file: choose one (double-click the cell)."
                continue
            jobs.append(ExtractJob(m.id, m.epos.path, m.rrng.path))
        if not jobs:
            self._refresh_all()
            return
        settings = self.extraction_settings()
        self._worker = MetaExtractWorker(jobs, settings, self)
        self._worker.step.connect(self._on_step)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_measurement_failed)
        self._worker.finished.connect(self._on_worker_finished)
        self._running = {}
        self._job_count, self._jobs_done = len(jobs), 0
        self._progress.setRange(0, len(jobs) * (len(compare.STEPS) + 1))
        self._progress.setValue(0)
        self._progress.setVisible(True)
        self._worker.start()
        self._update_buttons()

    def cancel(self, _checked: bool = False) -> None:
        if self.is_computing():
            self._worker.request_cancel()

    def stop(self) -> None:
        """Cancel and wait for the workers (the window closes)."""
        for worker in (self._worker, self._scan_worker):
            if worker is not None and worker.isRunning():
                worker.request_cancel()
                worker.wait()

    def _by_id(self, job_id: str) -> cs.Measurement | None:
        return next((m for m in self._session.measurements if m.id == job_id), None)

    def _on_step(self, job_id: str, name: str) -> None:
        self._running = {job_id: f"computing: {name}"}
        steps = ("reading", *compare.STEPS)
        position = steps.index(name) if name in steps else 0
        self._progress.setValue(self._jobs_done * len(steps) + position)
        m = self._by_id(job_id)
        label = m.label if m is not None else ""
        self._progress.setFormat(f"{self._jobs_done + 1} of {self._job_count}: {label}, {name}")
        self._refresh_all(replot=False)

    def _on_done(self, job_id: str, result) -> None:
        """A measurement computed (an `Extracted`), or some of its pairs (key -> `PairField`)."""
        self._jobs_done += 1
        self._running = {}
        m = self._by_id(job_id)
        if m is not None:
            if isinstance(result, dict):
                if m.result is not None:
                    m.result.fields.update(result)
            else:
                m.result, m.failure = result, None
        self._refresh_all()

    def _on_measurement_failed(self, job_id: str, message: str) -> None:
        """One measurement failed: the message stays with its row (status column and tooltip), the
        others are computed on; not the view-wide banner of the dataset tabs' `_on_failed`."""
        self._jobs_done += 1
        self._running = {}
        m = self._by_id(job_id)
        if m is not None:
            m.failure = message
            log.warning("meta analysis: %s failed: %s", m.epos.path, message)
        self._refresh_all(replot=False)

    def _on_worker_finished(self) -> None:
        self._running = {}
        self._progress.setVisible(False)
        self._refresh_all()
        self.view_all()

    def wait(self) -> None:
        """Block until the computation has finished (tests, scripts); its signals are delivered
        by the next pass of the event loop."""
        if self._worker is not None:
            self._worker.wait()

    # --- session ---------------------------------------------------------------------------------

    def _on_save(self, _checked: bool = False) -> None:
        start = str(self._session_path) if self._session_path else str(Path(self._folder()) / f"meta_analysis{cs.SUFFIX}")
        path, _ = QFileDialog.getSaveFileName(self.window(), "Save session", start, f"Meta analysis session (*{cs.SUFFIX})")
        if not path:
            return
        path = str(Path(path).with_suffix(cs.SUFFIX))
        try:
            self.save_session(path)
        except OSError as exc:
            self._error_banner.show_error("The session could not be saved", str(exc))

    def save_session(self, path) -> None:
        cs.save_session(self.session, path)
        self._session_path = Path(path)
        self._remember_folder(path)

    def _on_open(self, _checked: bool = False) -> None:
        path, _ = QFileDialog.getOpenFileName(self.window(), "Open session", self._folder(), SESSION_FILES)
        if not path:
            return
        try:
            self.open_session(path)
        except Exception as exc:  # whatever a damaged file leads to: a message, the details in the log
            log.exception("The session could not be opened")
            self._error_banner.show_error("The session could not be opened", str(exc))

    def open_session(self, path) -> None:
        """Replace the measurements by those of the session in `path`, with its settings and plot
        choices (shown, not remembered as this view's defaults)."""
        session = cs.load_session(path)
        self._error_banner.clear()
        self._session = session
        self._session_path = Path(path)
        self._remember_folder(path)
        settings, view = session.settings, session.view
        self._custom = dict(settings.isotopes)
        self._selected = [k for k in (view.get("pairs") or []) if isinstance(k, str)]
        self._selection_made = bool(self._selected)
        with self._view_settings.muted():
            self._pixel_spin.setValue(settings.pixel_size)
            self._min_field_spin.setValue(session.min_counts.field)
            self._min_pme_spin.setValue(session.min_counts.pme)
            self._min_pmi_spin.setValue(session.min_counts.pmi)
            self._min_composition_spin.setValue(session.min_counts.composition)
            self._projection.set_choice(settings.projection.view, settings.projection.theta)
            if view.get("legend") in (LEGEND_INSIDE, LEGEND_OUTSIDE):
                self._legend_combo.setCurrentIndex(self._legend_combo.findData(view["legend"]))
            self._wanted_element = view.get("element") if isinstance(view.get("element"), str) else None
            for key, combo in (("x", self._x_combo), ("y", self._y_combo), ("color_by", self._color_combo),
                               ("local_points_color", self._cloud_color_combo)):
                if view.get(key) is not None and combo.findData(view[key]) >= 0:
                    combo.setCurrentIndex(combo.findData(view[key]))
            if view.get("colormap") in META_COLORMAPS:
                self._colormap_combo.setCurrentText(view["colormap"])
            for key, check in (("error_bars", self._error_bars_check), ("error_bar_caps", self._caps_check),
                               ("local_points", self._clouds_check),
                               ("color_by_on", self._color_check), ("reverse_colormap", self._reverse_check),
                               ("fit_local_points", self._fit_clouds_check), ("weighted", self._weighted_check)):  # fmt: skip
                if isinstance(view.get(key), bool):
                    check.setChecked(view[key])
            if isinstance(view.get("fits"), list):
                for degree, check in self._fit_checks.items():
                    check.setChecked(degree in view["fits"])
            self._pair_combo.clear()
        self._scans = {}
        self._fill_pairs()
        self._refresh_all()
        self._scan_ranges()

    # --- table ----------------------------------------------------------------------------------

    def table_columns(self) -> dict:
        """The exported table: `compare_session.measurement_table` with the field of each pair shown,
        the status and each pair's overlap warning as shown."""
        columns = cs.measurement_table(self.session, pairs=list(self._selected))
        columns["Status"] = [self._status_text(m) for m in self._session.measurements]
        rows = [self._row_pairs(m) for m in self._session.measurements]
        for key in self._selected:
            notes = []
            for found, scan in rows:
                pair = dict(found).get(key)
                notes.append(notes_text(pair, scan.states, scan.compositions) if pair is not None and pair.overlaps else None)
            columns[f"{compare.pair_label(key)} overlaps"] = notes
        return columns

    def _status_text(self, m: cs.Measurement) -> str:
        status = self.status(m)
        text = STATUS_TEXT.get(status, status)
        outdated = [compare.pair_label(k) for k in self._outdated_pairs(m)]
        if outdated:
            text += "; " + ", ".join(outdated) + " outdated"
        return text

    def _on_export_table(self, _checked: bool = False) -> None:
        open_table_export(self, "Measurements", self.table_columns, self.plot_parameters())

    def _fill_row(self, row: int, m: cs.Measurement) -> None:
        status = self.status(m)
        for column, key in enumerate(COLUMN_KEYS):
            tip = ""
            icon = None
            if key == "status":
                text = self._status_text(m)
                outdated = self._outdated_pairs(m)
                icon = _icon_for_status(self, OUTDATED if outdated else status)
                if status == cs.FAILED:
                    tip = m.failure or ""
                elif status == OUTDATED:
                    tip = "Computed with another pixel size or projection; compute again to plot it."
                elif self.lacks_atoms(m):
                    tip = "Computed before LIME had local atom fractions; compute again for them."
                elif outdated:
                    tip = (f"The field of {', '.join(compare.pair_label(k) for k in outdated)} was computed with other "
                           "isotopes (or not yet); computing again computes only these pairs.")  # fmt: skip
                failed = [compare.pair_label(k) for k in self._selected if self.pair_status(m, k) == cs.FAILED]
                if failed and status == cs.DONE:
                    errors = [m.result.fields[k].error for k in self._selected if self.pair_status(m, k) == cs.FAILED]
                    tip = "\n".join(filter(None, [tip, *errors]))
            elif key == "pairs":
                found, scan = self._row_pairs(m)
                if m.rrng is None:
                    text, tip = "", "No range file yet."
                elif scan is None:
                    text, tip = "…", "Looking for the charge state pairs of the range file."
                elif scan.error:
                    text, tip = "range file not read", scan.error
                elif not self._selected:
                    text, tip = "none shown", "Choose the pairs to show under \"Pairs\"."
                else:
                    parts, tips, warning = [], [], False
                    for pair_key, pair in found:
                        label = compare.pair_label(pair_key)
                        if pair is None:
                            parts.append(f"{label}: not in this file")
                            tips.append(f"{label}: the range file has no such pair on the chosen isotopes.")
                            continue
                        parts.append(f"{label} ({', '.join(isotope_label(i, pair.element) for i in pair.isotopes)})")
                        warning = warning or has_warning(pair, scan.compositions)
                        lines = overlap_lines(pair, scan.states, scan.compositions)
                        tips.append(f"{label}:\n" + ("\n".join(lines) or "No overlap flagged."))
                    text, tip = "; ".join(parts), "\n\n".join(tips)
                    icon = self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxWarning) if warning else None
            elif key == "epos":
                text, tip = m.epos.name, m.epos.path
            elif key == "rrng":
                text = "" if m.rrng is None else m.rrng.name
                tip = "Double-click to choose a range file." if m.rrng is None else m.rrng.path
            else:
                text = _metadata_text(key, m.metadata.get(key))
            item = QTableWidgetItem(text)
            editable = key in cs.METADATA_KEYS
            flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
            if editable:
                flags |= Qt.ItemFlag.ItemIsEditable
            item.setFlags(flags)
            if tip:
                item.setToolTip(tip)
            if icon is not None:
                item.setIcon(icon)
            self._table.setItem(row, column, item)

    def _refresh_all(self, replot: bool = True) -> None:
        self._filling = True
        try:
            rows = self._session.measurements
            selected = self._selected_rows()
            self._table.setRowCount(len(rows))
            for row, m in enumerate(rows):
                self._fill_row(row, m)
            for row in selected:
                if row < len(rows):
                    self._table.selectRow(row)
            self._fill_elements()
            self._table.resizeColumnsToContents()
            for column, key in enumerate(COLUMN_KEYS):
                if key in ("epos", "rrng", "note", "pairs") and self._table.columnWidth(column) > 240:
                    self._table.setColumnWidth(column, 240)
        finally:
            self._filling = False
        self._update_buttons()
        if replot:
            self._replot()

    # --- plot -----------------------------------------------------------------------------------

    def _plotted(self) -> list[tuple[int, cs.Measurement]]:
        """The measurements in the plot: those done with the current settings."""
        return [(k, m) for k, m in enumerate(self._session.measurements) if self.status(m) == cs.DONE]

    def _colormap(self) -> pg.ColorMap:
        cmap = get_colormap(self._colormap_combo.currentText())
        if self._reverse_check.isChecked():
            # a copy: pyqtgraph hands out one shared object per scale, which `reverse` changes in place
            cmap = copy.deepcopy(cmap)
            cmap.reverse()
        return cmap

    def _key(self, key: str) -> str:
        """The key whose values `key` has: the atom fraction that of the element chosen
        ("composition:Sb", `compare.element_key`), any other key as it is."""
        return compare.element_key(key, self._element_combo.currentText() or None)

    def _fill_elements(self) -> None:
        """The elements of "Element": those of every result shown, sorted; the one chosen stays (a
        session's choice once a result has it)."""
        found = sorted({e for m in self._session.measurements if self.status(m) == cs.DONE for e in m.result.composition})
        current = self._element_combo.currentText() or self._wanted_element
        if [self._element_combo.itemText(k) for k in range(self._element_combo.count())] == found and (
            current is None or self._element_combo.currentText() == current or current not in found
        ):
            return
        self._element_combo.blockSignals(True)
        try:
            self._element_combo.clear()
            self._element_combo.addItems(found)
            index = self._element_combo.findText(current) if current else -1
            self._element_combo.setCurrentIndex(index if index >= 0 else (0 if found else -1))
        finally:
            self._element_combo.blockSignals(False)
        if self._element_combo.currentText() == self._wanted_element:
            self._wanted_element = None

    def _shown_value(self, m: cs.Measurement, key: str, pair: str | None = None) -> tuple[float, float]:
        """(value, error) of a measurement as shown: in the unit of the quantity (PME and PMI in %,
        an atom fraction in at.%); a field or CSR that of the pair `pair`; the atom fraction that
        of the element chosen."""
        key = self._key(key)
        value, error = compare.mean_value(m.result, m.metadata, key, pair)
        factor = compare.quantity(key).factor
        return value * factor, error * factor

    def _shown_points(self, m: cs.Measurement, x_key: str, y_key: str, minimum: compare.MinCounts, pair: str | None = None):
        x_key, y_key = self._key(x_key), self._key(y_key)
        x, y = compare.local_points(m.result, x_key, y_key, minimum, pair)
        return x * compare.quantity(x_key).factor, y * compare.quantity(y_key).factor

    def _series(self) -> list[str | None]:
        """The series of the plot: one per pair shown where field or CSR is on an axis, else one."""
        keys = (self._x_combo.currentData(), self._y_combo.currentData())
        if any(compare.quantity(k).per_pair for k in keys) and self._selected:
            return list(self._selected)
        return [None]

    def _color_pair(self) -> str | None:
        """The pair a color by field or CSR follows: the first one shown."""
        return self._selected[0] if self._selected else None

    def _colors(self, shown) -> tuple[list[tuple], tuple[float, float] | None]:
        """The color of each measurement shown, and the range of the color scale (None without:
        a color per measurement, also when no measurement has a value of the chosen quantity)."""
        self._color_fallback = False
        by_measurement = [MEASUREMENT_COLORS[k % len(MEASUREMENT_COLORS)] for k, _ in shown]
        if not self._color_check.isChecked():
            return by_measurement, None
        key = self._color_combo.currentData()
        values = [self._shown_value(m, key, self._color_pair())[0] for _, m in shown]
        finite = [v for v in values if math.isfinite(v)]
        if not finite:
            self._color_fallback = bool(shown)
            return by_measurement, None
        lo, hi = min(finite), max(finite)
        cmap = self._colormap()
        colors = []
        for v in values:
            if not math.isfinite(v):
                colors.append(NO_VALUE_GREY)
                continue
            share = 0.5 if hi == lo else (v - lo) / (hi - lo)
            c = cmap.map(np.array([share]), mode="qcolor")[0]
            colors.append((c.red(), c.green(), c.blue()))
        return colors, (lo, hi)

    def _show_color_bar(self, levels: tuple[float, float] | None) -> None:
        layout = self._plot.getPlotItem().layout
        if levels is None:
            if self._color_bar_shown:
                layout.removeItem(self._color_bar)
                self._color_bar.setParentItem(None)
                self._plot.scene().removeItem(self._color_bar)
                self._color_bar_shown = False
            return
        lo, hi = levels
        if hi == lo:
            lo, hi = lo - 0.5, hi + 0.5
        self._color_bar.setColorMap(self._colormap())
        self._color_bar.setLevels((lo, hi))
        self._color_bar.set_display_range(lo, hi)
        self._color_bar.getAxis("left").setLabel(color_bar_label(self._key(self._color_combo.currentData())))
        if not self._color_bar_shown:
            layout.addItem(self._color_bar, 2, 5)
            layout.setColumnFixedWidth(4, 5)
            self._color_bar_shown = True

    def _on_axes_changed(self, *_args) -> None:
        self._replot()
        self.view_all()

    def _on_legend_changed(self, *_args) -> None:
        """Inside or outside: the plot shows every point again, with room for a legend inside."""
        self.view_all()

    def _on_view_all(self, *_args) -> None:
        """pyqtgraph's "View All" or "A" button: `view_all` (a bound method, see `__init__`)."""
        self._plot.getPlotItem().autoBtn.hide()
        self.view_all()

    def view_all(self) -> None:
        """Show every point of the plot -- the means with their error bars and the local points --,
        with a margin; a y axis of PME or PMI from 0 (unless a point lies below) to a margin above
        the highest point or error bar. Called after every computation, for another quantity on an
        axis, whenever the measurements in the plot change and by pyqtgraph's "View All" and "A";
        pyqtgraph's own automatic range is off after any zoom or pan and would keep the range of
        other data. A legend inside then gets room at the top if no corner is free
        (`_place_legend`)."""
        box = self._plot.getPlotItem().getViewBox()
        xs, ys = self._extent
        ok = np.isfinite(xs) & np.isfinite(ys)
        if not ok.any():
            box.enableAutoRange()
            self._place_legend()
            return
        xs, ys = xs[ok], ys[ok]
        x_range = _padded(float(xs.min()), float(xs.max()))
        lo, hi = _padded(float(ys.min()), float(ys.max()))
        if self._y_combo.currentData() in PERCENT_RANGE_KEYS and ys.min() >= 0.0:
            lo, hi = 0.0, _padded(0.0, float(ys.max()))[1]
        box.setRange(xRange=x_range, yRange=(lo, hi), padding=0)
        self._place_legend()

    _legend_corner = (0, 0)

    def _legend_outside(self) -> bool:
        return self._legend_combo.currentData() == LEGEND_OUTSIDE

    def _place_legend(self, make_room: bool = True) -> bool:
        """Place the legend inside or outside the plot ("Legend"); returns whether anything changed
        (the export's `after_layout` then lays the plot out again, so an export places it by the
        same rules at its own size and fonts).

        Inside: into the corner of the plot area with the fewest points and points of the fit curves
        under it (as matplotlib's `legend()` of the earlier script does, "best"; top left on a tie).
        If every corner has a point under it, the y range grows at the top until the legend fits
        above the highest point (issue #126: the legend covers no data); `make_room` off leaves the
        range alone. A legend that cannot do that -- wider than the plot area, or higher than the
        room that can be made -- is placed as outside (issue #130).

        Outside: right of the plot and its color bar, in a column of the plot's layout as wide as the
        legend, or, where the plot area would keep less than `LEGEND_MIN_PLOT` of the width, in a row
        below the plot, in as many columns as fit. A legend higher than what leaves the plot area
        `LEGEND_MIN_PLOT_HEIGHT` of the height runs out of the figure at the bottom (`_legend_cut`,
        said by the export dialog); it never covers the plot."""
        if not self._legend.isVisible():  # left out of an export: no room for it either
            return self._show_legend_room(None)
        before = self._legend_state()
        plot = self._plot.getPlotItem()
        self._show_legend_room(None)  # decided on the plot area without any room for the legend
        self._compact_legend(False)
        self._legend_cut = False
        plot.layout.activate()
        box = plot.getViewBox()
        grown = False
        size = None
        if not self._legend_outside():
            size = self._legend_size_inside(box.width(), box.height())
        if size is None:
            self._place_legend_outside(plot, box)
        else:
            grown = self._place_legend_inside(box, size, make_room)
        return grown or self._legend_state() != before

    def _place_legend_inside(self, box, size, make_room: bool) -> bool:
        """The legend of `size` into a corner of `box`; returns whether the y range grew."""
        if self._legend.parentItem() is not box:
            self._legend.setParentItem(box)
        # The points and samples along the fit curves: the legend should cover neither
        xs = np.concatenate([self._extent[0], self._curve_points[0]])
        ys = np.concatenate([self._extent[1], self._curve_points[1]])
        ok = np.isfinite(xs) & np.isfinite(ys)
        xs, ys = xs[ok], ys[ok]
        laid_out = box.width() > 0 and box.height() > 0 and size.width() > 0
        width, height = LEGEND_SHARE
        if laid_out:
            width = (size.width() + LEGEND_OFFSET) / box.width()
            height = (size.height() + LEGEND_OFFSET) / box.height()

        def fractions():
            (x0, x1), (y0, y1) = box.viewRange()
            if not (xs.size and x1 > x0 and y1 > y0):
                return np.empty(0), np.empty(0)
            fx = (xs - x0) / (x1 - x0)  # 0 left, 1 right
            fy = (y1 - ys) / (y1 - y0)  # 0 top, 1 bottom
            inside = (fx >= 0) & (fx <= 1) & (fy >= 0) & (fy <= 1)
            return fx[inside], fy[inside]

        def under(fx, fy, cx: int, cy: int) -> int:
            in_x = fx <= width if cx == 0 else fx >= 1 - width
            in_y = fy <= height if cy == 0 else fy >= 1 - height
            return int(np.count_nonzero(in_x & in_y))

        grown = False
        corners = ((0, 0), (1, 0), (0, 1), (1, 1))
        fx, fy = fractions()
        corner = min(corners, key=lambda c: under(fx, fy, *c))
        if make_room and laid_out and under(fx, fy, *corner) > 0:
            # no corner free: room at the top, the legend's height above the highest point shown
            room = min(LEGEND_MAX_ROOM, height + LEGEND_ROOM_MARGIN)
            (x0, x1), (y0, y1) = box.viewRange()
            top = y1 - float(fy.min()) * (y1 - y0)  # the highest point shown
            box.setRange(xRange=(x0, x1), yRange=(y0, (top - room * y0) / (1.0 - room)), padding=0)
            fx, fy = fractions()
            corner = min(corners[:2], key=lambda c: under(fx, fy, *c))
            grown = True
        self._legend_corner = corner
        cx, cy = corner
        offset = (LEGEND_OFFSET if cx == 0 else -LEGEND_OFFSET, LEGEND_OFFSET if cy == 0 else -LEGEND_OFFSET)
        self._anchor_legend(corner, corner, offset)
        return grown

    def _place_legend_outside(self, plot, box) -> None:
        if self._legend.parentItem() is not plot:
            self._legend.setParentItem(plot)
        full, area, height = plot.width(), box.width(), box.height()
        size = self._measured_legend(1)
        if height > 0 and size.height() > height and len(self._legend.items) > 1:
            size = self._measured_legend(2)
        column = math.ceil(size.width()) + 2 * LEGEND_OFFSET
        laid_out = full > 0 and area > 0 and height > 0
        if not laid_out or (area - column >= LEGEND_MIN_PLOT * full and size.height() <= height):
            self._show_legend_room(column)
            plot.layout.activate()
            top = box.geometry().top()  # the plot area's top edge, in the plot item's coordinates
            self._anchor_legend((1, 0), (1, 0), (-LEGEND_OFFSET, top))
            return
        self._compact_legend(True)
        for columns in range(min(4, max(1, len(self._legend.items))), 0, -1):
            size = self._measured_legend(columns)
            if size.width() <= full:
                break
        wanted = math.ceil(size.height()) + LEGEND_OFFSET
        # More would push the plot item beyond its size (an export's page) and shrink the whole figure
        free = max(0.0, math.floor(height - LEGEND_MIN_PLOT_HEIGHT * plot.height()))
        self._legend_cut = size.height() > free + 1 or size.width() > full + 1
        self._show_legend_room(min(wanted, free), below=True)
        plot.layout.activate()
        self._anchor_legend((0.5, 0), (0.5, 0), (0, self._legend_room.geometry().top()))

    def _compact_legend(self, compact: bool) -> None:
        margins = (LEGEND_COMPACT_MARGIN,) * 4 if compact else self._legend_margins
        self._legend.layout.setContentsMargins(*margins)
        self._legend.layout.setVerticalSpacing(LEGEND_COMPACT_ROW_SPACING if compact else self._legend_row_spacing)

    def _export_warning(self) -> str:
        """Said by the export dialog where the legend does not fit the frame (issue #130)."""
        if not (self._legend.isVisible() and self._legend_cut):
            return ""
        return ("The legend does not fit into the frame at this size and is cut off: make the frame larger "
                "or the font smaller, or untick \"Legend\".")

    def _anchor_legend(self, item_pos, parent_pos, offset) -> None:
        self._legend_anchor = (item_pos, parent_pos, offset)
        self._legend.anchor(itemPos=item_pos, parentPos=parent_pos, offset=offset)

    def _show_legend_room(self, size: float | None, below: bool = False) -> bool:
        """The room of a legend outside: a column `size` px wide right of the plot, or `below` it a
        row `size` px high (None: none); whether that changed."""
        spec = None if size is None else (below, float(size))
        if spec == self._legend_room_spec:
            return False
        layout = self._plot.getPlotItem().layout
        room = self._legend_room
        if self._legend_room_shown:
            layout.removeItem(room)
            room.setParentItem(None)
            if room.scene() is not None:
                room.scene().removeItem(room)
        self._legend_room_shown = spec is not None
        self._legend_room_spec = spec
        if spec is not None:
            unlimited = 16777215.0  # Qt's QWIDGETSIZE_MAX
            room.setMinimumSize(0.0 if below else size, size if below else 0.0)
            room.setMaximumSize(unlimited if below else size, size if below else unlimited)
            if below:
                layout.addItem(room, 4, 0, 1, 6)  # under the axis, across the axes and the color bar
            else:
                layout.addItem(room, 2, 6)
        return True

    def _legend_state(self) -> tuple:
        """Where the legend stands and how: parent, room, columns, anchor."""
        return (self._legend.parentItem(), self._legend_room_spec, self._legend.columnCount, self._legend_anchor)

    def _save_legend_layout(self):
        """For an export: the call that places the legend as it stands now again."""
        return partial(self._restore_legend, self._legend_state(), self._legend_corner)

    def _restore_legend(self, state: tuple, corner: tuple) -> None:
        parent, room, columns, anchor = state
        if self._legend.parentItem() is not parent:
            self._legend.setParentItem(parent)
        if room is None:
            self._show_legend_room(None)
        else:
            self._show_legend_room(room[1], below=room[0])
        self._compact_legend(room is not None and room[0])
        self._measured_legend(columns)
        self._plot.getPlotItem().layout.activate()
        self._legend_corner = corner
        self._anchor_legend(*anchor)

    def _on_plot_resized(self) -> None:
        """The legend again for the plot's new size. The y range grows only for a legend that comes
        back inside; otherwise a resize leaves the range as the user has it."""
        comes_back = not self._legend_outside() and self._legend.parentItem() is self._plot.getPlotItem()
        self._place_legend(make_room=comes_back)

    def _measured_legend(self, columns: int):
        """The legend's size in `columns` columns at the fonts set now (an export's; its layout
        activated first, as `multiplicity_view._fit_legend` does)."""
        legend = self._legend
        if legend.columnCount != columns:
            legend.setColumnCount(columns)
        legend.layout.activate()
        # `updateSize` adds up the entries' current widths, which the layout stretched to the
        # widest label (of the other column count too): back to their own size first
        for _sample, label in legend.items:
            label.resize(label.effectiveSizeHint(Qt.SizeHint.PreferredSize))
        legend.updateSize()
        legend.layout.activate()
        return legend.geometry().size()  # not `LegendItem.size`: pyqtgraph keeps an option there

    def _legend_size_inside(self, width: float, height: float):
        """The size of a legend inside a plot area of `width` x `height`, set to the number of columns
        that gives it: one, or more where one would take more than `LEGEND_MAX_HEIGHT` of the height.
        None if no number of columns (up to three) fits the width and the room that can be made."""
        if width <= 0 or height <= 0:
            return self._measured_legend(1)  # not laid out yet
        highest = (LEGEND_MAX_ROOM - LEGEND_ROOM_MARGIN) * height - LEGEND_OFFSET
        fitting = []
        for columns in range(1, min(3, max(1, len(self._legend.items))) + 1):
            size = self._measured_legend(columns)
            if size.width() + LEGEND_OFFSET <= width and size.height() <= highest:
                if size.height() <= LEGEND_MAX_HEIGHT * height:
                    return size
                fitting.append((size.height(), columns))
        return self._measured_legend(min(fitting)[1]) if fitting else None

    def _legend_sample(self, text: str, **marker) -> None:
        """An entry of the legend for something the plot does not draw as one item of its own: a
        marker (`ScatterPlotItem` options; the legend draws a `PlotDataItem`'s marker from its inner
        scatter item, which takes the style only with data)."""
        self._legend.addItem(pg.ScatterPlotItem(**marker), text)

    def _legend_line(self, text: str, pen) -> None:
        """An entry of the legend for a line: a fit's style, in `pen`."""
        self._legend.addItem(pg.PlotDataItem(pen=pen), text)

    def _peaks(self, pair: str, members) -> str | None:
        """The peaks a pair's field comes from, as found in the measurements' range files:
        "¹²¹Sb²⁺ / ¹²¹Sb⁺"; per group of measurements if their range files give other isotopes;
        None without a measurement with that pair. For the export's parameters (no longer in the
        legend, issue #126)."""
        groups: dict[str, list[str]] = {}
        for _, m in members:
            kept = m.result.fields.get(pair)
            if kept is not None and kept.error is None:
                groups.setdefault(field_peaks_text(kept.pair), []).append(m.label)
        if not groups:
            return None
        if len(groups) == 1:
            return next(iter(groups))
        return "; ".join(f"{text} ({', '.join(labels)})" for text, labels in groups.items())

    def _update_title(self, shown) -> None:
        """The material or specimen as the plot's title, when every measurement shown has the same."""
        plot = self._plot.getPlotItem()
        entries = {str(m.metadata.get("specimen") or "").strip() for _, m in shown}
        title = entries.pop() if len(entries) == 1 else ""
        if title:
            plot.setTitle(title, color=theme_color("foreground"))
        else:
            plot.setTitle(None)
            plot.titleLabel.setText("")

    def _replot(self, *_args) -> None:
        plot = self._plot.getPlotItem()
        for item in list(plot.listDataItems()) + [i for i in plot.items if isinstance(i, pg.ErrorBarItem)]:
            plot.removeItem(item)
        self._legend.clear()
        x_key, y_key = self._key(self._x_combo.currentData()), self._key(self._y_combo.currentData())
        x_q, y_q = compare.quantity(x_key), compare.quantity(y_key)
        plot.setLabel("bottom", axis_label(x_key))
        plot.setLabel("left", axis_label(y_key))
        shown = self._plotted()
        colors, levels = self._colors(shown)
        fill = {m.id: c for (_, m), c in zip(shown, colors, strict=True)}
        self._show_color_bar(levels)
        self._update_title(shown)
        clouds_possible = x_q.local and y_q.local
        self._clouds_check.setEnabled(clouds_possible)
        self._fit_clouds_check.setEnabled(clouds_possible)
        minimum = self.min_counts()
        foreground = theme_color("foreground")
        series = self._series()
        multi = len(series) > 1
        cloud_choice = clouds_possible and self._clouds_check.isChecked() and multi
        self._cloud_color_combo.setEnabled(cloud_choice)
        self._cloud_color_label.setEnabled(cloud_choice)
        self._caps_check.setEnabled(self._error_bars_check.isChecked())
        in_series_color = multi and self._cloud_color_combo.currentData() == LOCAL_COLOR_SERIES
        extent_x, extent_y = [], []
        clouds_drawn = False
        any_means = False
        drawn = []  # per series: (pair, outline, members with a mean, means, pooled local points)
        ids = []
        named = []  # the measurements with a mean: (measurement, its marker shape)
        for s, pair in enumerate(series):
            outline = series_colors()[s % len(series_colors())] if multi else foreground
            members = [(k, m) for k, m in shown if pair is None or self.pair_status(m, pair) == cs.DONE]
            means, pooled_x, pooled_y = [], [], []
            for k, m in members:
                color = fill[m.id]
                symbol = SERIES_MARKERS[s % len(SERIES_MARKERS)] if multi else (MARKERS[k % len(MARKERS)] if levels is None else "o")
                suffix = f", {compare.pair_label(pair)}" if multi else ""
                x, xe = self._shown_value(m, x_key, pair)
                y, ye = self._shown_value(m, y_key, pair)
                if clouds_possible:
                    cx, cy = self._shown_points(m, x_key, y_key, minimum, pair)
                    pooled_x.append(cx)
                    pooled_y.append(cy)
                    if self._clouds_check.isChecked() and cx.size:
                        alpha = int(255 * min(0.6, max(0.04, 25.0 / cx.size)))
                        cloud_color = outline if in_series_color else color
                        cloud = pg.ScatterPlotItem(cx, cy, size=6, symbol=symbol, pen=None, brush=pg.mkBrush(*cloud_color, alpha))
                        cloud.setZValue(1)
                        annotate_export(cloud, name=f"{m.label}, local points{suffix}")
                        plot.addItem(cloud)
                        extent_x.append(cx)
                        extent_y.append(cy)
                        clouds_drawn = True
                if not (math.isfinite(x) and math.isfinite(y)):
                    continue
                means.append((x, y, xe, ye))
                ids.append((m.id, pair))
                if not any(m.id == n.id for n, _ in named):
                    named.append((m, "o" if multi else symbol))
                if self._error_bars_check.isChecked():
                    bars = pg.ErrorBarItem(
                        x=np.array([x]), y=np.array([y]), width=2 * np.nan_to_num(np.array([xe])),
                        height=2 * np.nan_to_num(np.array([ye])), beam=0, pen=pg.mkPen(color, width=1.5),
                    )  # fmt: skip
                    bars.setZValue(4)
                    plot.addItem(bars)
                    if self._caps_check.isChecked():
                        self._add_caps(plot, x, y, xe, ye, color)
                    dx, dy = (0.0 if not math.isfinite(e) else e for e in (xe, ye))
                    extent_x.append(np.array([x - dx, x + dx]))
                    extent_y.append(np.array([y - dy, y + dy]))
                extent_x.append(np.array([x]))
                extent_y.append(np.array([y]))
                pen = pg.mkPen(outline, width=SERIES_OUTLINE_WIDTH if multi else 1.2)
                # no `name`: the plot would add it to the legend, which names the marker types only
                point = pg.ScatterPlotItem([x], [y], size=12, symbol=symbol, pen=pen, brush=pg.mkBrush(*color))
                point.setZValue(5)
                annotate_export(point, name=f"{m.label}{suffix}", columns={column_name("x error", compare.quantity(x_key).unit): [xe],
                                 column_name("y error", compare.quantity(y_key).unit): [ye]})
                plot.addItem(point)
            any_means = any_means or bool(means)
            drawn.append((pair, outline, members, means, pooled_x, pooled_y))
        self._extent = (np.concatenate(extent_x) if extent_x else np.empty(0),
                        np.concatenate(extent_y) if extent_y else np.empty(0))  # fmt: skip
        # The legend (issue #126): the marker types in neutral gray, the marker shape of each charge
        # state ratio with several, the fits; the measurements only without a color bar.
        if any_means:
            self._legend_sample(MEAN_LEGEND, symbol="o", size=12, pen=pg.mkPen(foreground, width=1.2),
                                brush=pg.mkBrush(*LEGEND_GREY))  # fmt: skip
        if clouds_drawn:
            self._legend_sample(LOCAL_LEGEND, symbol="o", size=6, pen=None, brush=pg.mkBrush(*LEGEND_GREY, 140))
        if multi:
            for s, (pair, outline, _members, _, _, _) in enumerate(drawn):
                self._legend_sample(ratio_text(pair), symbol=SERIES_MARKERS[s % len(SERIES_MARKERS)], size=12,
                                    pen=pg.mkPen(outline, width=SERIES_OUTLINE_WIDTH), brush=pg.mkBrush(0, 0, 0, 0))  # fmt: skip
        self._fits, self._q = [], {}
        curve_x, curve_y = [], []
        fitted = {}  # data name -> degrees drawn, for the legend
        for pair, outline, _members, means, pooled_x, pooled_y in drawn:
            mx = np.array([v[0] for v in means])
            my = np.array([v[1] for v in means])
            sy = np.array([v[3] for v in means])
            datasets = [("means", mx, my, sy if self._weighted_check.isChecked() else None)]
            if clouds_possible and self._fit_clouds_check.isChecked() and pooled_x:
                datasets.append(("local points", np.concatenate(pooled_x), np.concatenate(pooled_y), None))
            for data_name, fx, fy, sigma in datasets:
                fits = {}
                for degree in (1, 2, 3):
                    try:
                        fits[degree] = compare.poly_fit(fx, fy, degree, sigma=sigma)
                    except ValueError as error:  # not determined: a row with the reason, no curve
                        used = np.isfinite(fx) & np.isfinite(fy)
                        if sigma is not None:
                            used &= np.isfinite(sigma) & (sigma > 0)
                        fits[degree] = FitNotGiven(degree, int(np.count_nonzero(used)), sigma is not None, str(error))
                if all(isinstance(fits[d], compare.PolyFit) for d in (1, 2)):
                    self._q[(data_name, pair)] = compare.q_value(fits[1], fits[2])
                for degree, fit in fits.items():
                    if not self._fit_checks[degree].isChecked():
                        continue
                    self._fits.append((data_name, pair, fit))
                    if isinstance(fit, FitNotGiven):
                        continue
                    fitted.setdefault(data_name, set()).add(degree)
                    ok = np.isfinite(fx) & np.isfinite(fy)
                    grid = np.linspace(fx[ok].min(), fx[ok].max(), 200) if ok.any() else np.empty(0)
                    color, width = self._fit_color(data_name, outline if multi else None)
                    name = f"{fit.name} fit, {data_name}" + (f", {compare.pair_label(pair)}" if multi else "")
                    curve = pg.PlotDataItem(grid, fit(grid), pen=_fit_pen(degree, color, width))
                    annotate_export(curve, name=name)
                    if grid.size:
                        samples = np.linspace(grid[0], grid[-1], CURVE_SAMPLES)
                        curve_x.append(samples)
                        curve_y.append(fit(samples))
                    curve.setZValue(3)
                    plot.addItem(curve)
        self._curve_points = (np.concatenate(curve_x) if curve_x else np.empty(0),
                              np.concatenate(curve_y) if curve_y else np.empty(0))  # fmt: skip
        for data_name, text in (("means", FIT_LEGEND), ("local points", LOCAL_FIT_LEGEND)):
            degrees = sorted(fitted.get(data_name, ()))
            for degree in degrees:
                color, width = self._fit_color(data_name, LEGEND_GREY if multi else None, legend=True)
                label = text if len(degrees) == 1 else f"{text}, {compare.FIT_NAMES[degree]}"
                self._legend_line(label, _fit_pen(degree, color, width))
        if levels is None:  # no color bar: the colors name the measurements
            for m, symbol in named:
                self._legend_sample(m.label, symbol=symbol, size=12, pen=pg.mkPen(foreground, width=1.2),
                                    brush=pg.mkBrush(*fill[m.id]))  # fmt: skip
        self._fill_fit_table()
        self._update_hint(shown, clouds_possible)
        if ids != self._shown_ids:  # other points in the plot (computed, opened, removed, other pairs)
            self._shown_ids = ids
            self.view_all()
        else:
            self._place_legend()

    def _fit_color(self, data_name: str, series_color, legend: bool = False) -> tuple[tuple, float]:
        """Color and width of a fit's line: of a series its outline color (`series_color`), the
        means' fit wider; with one series the means' fit in the neutral color of the theme, the
        local points' in the accent color. In the legend the means' fit is neutral gray."""
        if series_color is not None:
            return series_color, (2.0 if data_name == "means" else 1.2)
        if data_name == "means":
            return (LEGEND_GREY if legend else theme_color("neutral_curve")), 2.0
        return theme_color("accent"), 1.5

    _shown_ids: list[str] | None = None

    @staticmethod
    def _add_caps(plot, x: float, y: float, xe: float, ye: float, color) -> None:
        """The caps of one point's error bars: "_" at y ± ye, "|" at x ± xe, `CAP_SIZE` px long whatever the
        zoom; a hint, not data, in "Export data…" (the errors are columns of the mean's series)."""
        for symbol, xs, ys, error in (("_", [x, x], [y - ye, y + ye], ye), ("|", [x - xe, x + xe], [y, y], xe)):
            if not (math.isfinite(error) and error > 0):
                continue
            caps = pg.ScatterPlotItem(xs, ys, size=CAP_SIZE, symbol=symbol, pen=pg.mkPen(color, width=1.5), brush=None)
            caps.setZValue(4)
            annotate_export(caps, exclude=True)
            plot.addItem(caps)

    def _update_hint(self, shown, clouds_possible: bool) -> None:
        n = len(self._session.measurements)
        outdated = sum(self.status(m) == OUTDATED for m in self._session.measurements)
        if not n:
            text = "Add the .epos files of a series (\"Add measurements…\"), give them their range file and compute."
        elif not shown:
            text = "No measurement computed with the current settings yet: compute."
            if outdated:
                text += f" {outdated} outdated (computed with other settings)."
        else:
            text = f"{len(shown)} of {n} measurements in the plot."
            if outdated:
                text += f" {outdated} outdated (computed with other settings): compute again to plot them."
            if not clouds_possible:
                text += " Local points only where both axes are field, PME, PMI or an atom fraction."
            keys = (self._x_combo.currentData(), self._y_combo.currentData())
            if any(compare.quantity(k).per_pair for k in keys) and not self._selected:
                text += " Choose the charge state pairs to show (\"Pairs\")."
            outdated_pairs = sum(bool(self._outdated_pairs(m)) for m in self._session.measurements)
            if outdated_pairs:
                text += f" {outdated_pairs} with pairs computed with other isotopes: compute again (only those pairs)."
            if self._color_fallback:
                name = compare.quantity(self._key(self._color_combo.currentData())).name
                text += f" No measurement has a {name[:1].lower() + name[1:] if not name[1:2].isupper() else name}: colored per measurement."
            efficiencies = {m.metadata.get("efficiency") for _, m in shown}
            if len(efficiencies) > 1 and {self._x_combo.currentData(), self._y_combo.currentData()} & {"pme", "pmi"}:
                text += " The measurements have different detection efficiencies: observed PME and PMI are not comparable."
        without_atoms = sum(self.lacks_atoms(m) for m in self._session.measurements)
        if without_atoms:
            text += (f" {without_atoms} computed before LIME had local atom fractions: compute again (\"Compute\") "
                     "for them.")  # fmt: skip
        self._hint.setText(text)

    def fit_rows(self) -> list[dict]:
        """The fit results as shown in the table below the plot (also the exported table)."""
        rows = []
        for data_name, pair, fit in self._fits:
            if isinstance(fit, FitNotGiven):
                rows.append({
                    "data": data_name, "series": compare.pair_label(pair) if pair else "", "fit": fit.name, "n": fit.n,
                    "r2": None, "r2_adjusted": None, "reduced_chi2": None, "weighted": fit.weighted,
                    "through_points": False, "q": None, "curvature": None, **_NO_CENTER, "note": fit.note,
                })  # fmt: skip
                continue
            through = fit.through_points
            q = self._q.get((data_name, pair), float("nan")) if fit.degree == 2 else float("nan")
            center = compare.derivatives_at_center(fit)
            rows.append({
                "data": data_name, "series": compare.pair_label(pair) if pair else "", "fit": fit.name, "n": fit.n,
                **{f"p{k}": float(c) for k, c in enumerate(fit.coefficients)},
                **{f"p{k}_err": float(e) for k, e in enumerate(fit.errors)},
                "r2": None if through else fit.r2, "r2_adjusted": None if through else fit.r2_adjusted,
                "reduced_chi2": fit.reduced_chi2 if fit.weighted and not through else None,
                "weighted": fit.weighted, "through_points": through,
                "q": None if through or not math.isfinite(q) else q,
                "curvature": None if fit.degree != 2 or through else compare.curvature_sign(fit),
                "x_center": center.center, "slope_center": center.slope, "slope_center_err": center.slope_error,
                "curvature_center": center.curvature, "curvature_center_err": center.curvature_error,
                "note": THROUGH_POINTS_NOTE if through else "",
            })  # fmt: skip
        return rows

    def _center_unit(self, name: str) -> str:
        """The unit of x̄ ("x_center"), of the slope (that of p1) or of the curvature (that of p2)."""
        if name == "x_center":
            return compare.quantity(self._x_combo.currentData()).unit
        return self._parameter_units()[1 if name.startswith("slope") else 2]

    def _parameter_units(self) -> list[str]:
        """The units of p0 ... p3 for the quantities on the axes (as shown: PME and PMI in %)."""
        x_unit = compare.quantity(self._x_combo.currentData()).unit
        y_unit = compare.quantity(self._y_combo.currentData()).unit
        return [parameter_unit(k, x_unit, y_unit) for k in range(4)]

    def _parameter_name(self, k: int, suffix: str = "") -> str:
        unit = self._parameter_units()[k]
        return f"p{k}{suffix} [{unit}]" if unit else f"p{k}{suffix}"

    def _fill_fit_table(self) -> None:
        rows = self.fit_rows()
        highest = max((_degree(row) for row in rows), default=1)
        names = ", ".join(self._parameter_name(k) for k in range(highest + 1))
        header = self._fit_table.horizontalHeaderItem
        header(fit_column("Parameters")).setText(f"Parameters: {names}")
        for title, name in (("Slope at center", "slope_center"), ("Curvature at center", "curvature_center")):
            unit = self._center_unit(name)
            header(fit_column(title)).setText(f"{title} [{unit}]" if unit else title)
        self._fit_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            given = "p0" in row
            params = ", ".join(format_value_with_error(row[f"p{k}"], row[f"p{k}_err"]) if math.isfinite(row[f"p{k}_err"])
                               else f"{row[f'p{k}']:.6g}" for k in range(_degree(row) + 1)) if given else "—"  # fmt: skip
            r2 = "— (through the points)" if row["through_points"] else f"{row['r2']:.4f}" if given else "—"
            cells = {
                "Data": row["data"] + (f", {row['series']}" if row["series"] else "") + (", weighted" if row["weighted"] else ""),
                "Fit": row["fit"], "n": str(row["n"]),
                "q": "" if row["q"] is None else f"{row['q']:.4g}",
                "Curvature": "" if row["curvature"] is None else ("convex (+1)" if row["curvature"] > 0 else "concave (−1)" if row["curvature"] < 0 else "0"),
                "Slope at center": _with_error(row["slope_center"], row["slope_center_err"]),
                "Curvature at center": _with_error(row["curvature_center"], row["curvature_center_err"]),
                "R²": r2,
                "adj. R²": "" if row["r2_adjusted"] is None or not math.isfinite(row["r2_adjusted"]) else f"{row['r2_adjusted']:.4f}",
                "χ²/dof": "" if row["reduced_chi2"] is None else f"{row['reduced_chi2']:.3g}",
                "Parameters": params,
                "Note": row["note"],
            }  # fmt: skip
            for title, text in cells.items():
                item = QTableWidgetItem(text)
                if title == "Data":
                    item.setToolTip(text)  # cut short where the table is narrow (`_FitTable`)
                self._fit_table.setItem(r, fit_column(title), item)
        self._fit_table.fit_columns_to_contents()

    def _fit_columns(self) -> dict:
        """The exported fit results, the columns named in words (`_FIT_COLUMN_NAMES`); the parameters'
        columns name their units ("p1 [%/(V/nm)]"), as do x̄ and the slope and curvature there."""
        rows = self.fit_rows()
        names = ["data", "series", "fit", "n", "weighted", "through_points", "p0", "p0_err", "p1", "p1_err", "p2", "p2_err", "p3",
                 "p3_err", "r2", "r2_adjusted", "reduced_chi2", "q", "curvature", "x_center", "slope_center",
                 "slope_center_err", "curvature_center", "curvature_center_err", "note"]  # fmt: skip

        def title(name: str) -> str:
            if name in _NO_CENTER:
                return column_name(_FIT_COLUMN_NAMES[name], self._center_unit(name))
            if not name.startswith("p") or not name[1:2].isdigit():
                return _FIT_COLUMN_NAMES[name]
            return self._parameter_name(int(name[1]), " error" if name.endswith("_err") else "")

        return {title(name): [row.get(name) for row in rows] for name in names}

    def _on_export_fits(self, _checked: bool = False) -> None:
        open_table_export(self, "Fit parameters", self._fit_columns, self.plot_parameters())

    def _apply_theme(self, *_args) -> None:
        restyle_view(self._plot)
        # The color bar is a plot of its own beside the plot, restyled as in every other view: its
        # frame and text in the theme's foreground (it kept the color it was built in before).
        restyle_axes(self._color_bar)
        self._replot()

    # --- export ---------------------------------------------------------------------------------

    def plot_parameters(self) -> dict:
        settings = self.extraction_settings()
        shown = self._plotted()
        isotopes = {
            compare.pair_label(k): ", ".join(str(i) for i in self._custom[k]) if k in self._custom else "proposed per range file"
            for k in self._selected
        }
        # the peaks each pair's field comes from, as found in the range files (no longer in the legend, #126)
        peaks = {}
        for k in self._selected:
            text = self._peaks(k, [(j, m) for j, m in shown if self.pair_status(m, k) == cs.DONE])
            if text is not None:
                peaks[compare.pair_label(k)] = text
        parameters = {
            "Pairs": [compare.pair_label(k) for k in self._selected],
            "Isotopes": isotopes,
            "Peaks": peaks,
            "Pixel size [nm]": settings.pixel_size,
            "Projection of the local values": settings.projection.describe(),
            "Minimum occupancy, field [ions of both charge states]": self._min_field_spin.value(),
            "Minimum occupancy, PME [ions]": self._min_pme_spin.value(),
            "Minimum occupancy, PMI [ranged ions]": self._min_pmi_spin.value(),
            "Minimum occupancy, atom fraction [ranged ions]": self._min_composition_spin.value(),
            "x": compare.quantity(self._key(self._x_combo.currentData())).label,
            "y": compare.quantity(self._key(self._y_combo.currentData())).label,
            "Error bars": self._error_bars_check.isChecked(),
            "Error bar caps": self._error_bars_check.isChecked() and self._caps_check.isChecked(),
            "Local points": self._clouds_check.isChecked() and self._clouds_check.isEnabled(),
            "Local point color": ("per series" if self._cloud_color_combo.isEnabled()
                                  and self._cloud_color_combo.currentData() == LOCAL_COLOR_SERIES else "per measurement"),
            "Color by": (compare.quantity(self._key(self._color_combo.currentData())).label if self._color_check.isChecked()
                          else "measurement"),
            "Legend": self._legend_combo.currentData(),
            "Color scale": self._colormap_combo.currentText() + (" (reversed)" if self._reverse_check.isChecked() else ""),
            "Fits": ", ".join(compare.FIT_NAMES[d] for d, c in self._fit_checks.items() if c.isChecked()) or "none",
            "Fits also to local points": self._fit_clouds_check.isChecked(),
            "Weighted": self._weighted_check.isChecked(),
            "Measurements": [f"{m.label}: {m.epos.name}, range file {m.rrng.name if m.rrng else 'none'}" for _, m in shown],
            "Detection efficiencies": {m.label: m.metadata.get("efficiency") for _, m in shown},
        }  # fmt: skip
        units = self._parameter_units()
        for k, row in enumerate(self.fit_rows()):
            series = f" of {row['series']}" if row["series"] else ""
            if "p0" not in row:
                parameters[f"Fit {k + 1}"] = f"{row['fit']} to the {row['data']}{series}, n = {row['n']}: not given. {row['note']}"
                continue
            degree = _degree(row)
            values = ", ".join(f"p{i} = {row[f'p{i}']:.6g} ± {row[f'p{i}_err']:.2g}" + (f" [{units[i]}]" if units[i] else "")
                               for i in range(degree + 1))  # fmt: skip
            quality = "through the points" if row["through_points"] else f"R² = {row['r2']:.5f}, adjusted {row['r2_adjusted']:.5f}"
            extra = f", q = {row['q']:.5g}" if row["q"] is not None else ""
            slope_unit, curvature_unit = self._center_unit("slope_center"), self._center_unit("curvature_center")
            x_unit = self._center_unit("x_center")
            extra += (f"; at the center x̄ = {row['x_center']:.6g}{f' {x_unit}' if x_unit else ''}: slope "
                      f"{_with_error(row['slope_center'], row['slope_center_err'])}{f' [{slope_unit}]' if slope_unit else ''}, "
                      f"curvature {_with_error(row['curvature_center'], row['curvature_center_err'])}"
                      f"{f' [{curvature_unit}]' if curvature_unit else ''}")  # fmt: skip
            parameters[f"Fit {k + 1}"] = f"{row['fit']} to the {row['data']}{series}, n = {row['n']}: {values}; {quality}{extra}"
        return parameters

    def sizeHint(self) -> QSize:
        return QSize(1100, 700)


class _FitTable(QTableWidget):
    """The fit table: every column as wide as its contents, except "Data", which gets at most the room
    the columns "Fit", "q" and "Curvature" leave in the visible width (its text then cut short, in full
    as the cell's tooltip), so that q and the curvature show without scrolling (issue #128: beside the
    plot of a window 1400 px wide the table is about 320 px wide, and "local points, CSR Al ++/+,
    weighted" alone took 200 of them). Dragging a column's edge still sets any width."""

    _BEFORE = ("Fit", "q", "Curvature")

    def __init__(self) -> None:
        super().__init__(0, len(FIT_TABLE_COLUMNS))
        self._natural_data_width: int | None = None

    def fit_columns_to_contents(self) -> None:
        self.resizeColumnsToContents()
        self._natural_data_width = self.columnWidth(fit_column("Data"))
        self._fit_data_column()

    def _fit_data_column(self) -> None:
        if self._natural_data_width is None:
            return
        room = self.viewport().width() - sum(self.columnWidth(fit_column(t)) for t in self._BEFORE)
        floor = self.fontMetrics().horizontalAdvance("local …") + 12
        self.setColumnWidth(fit_column("Data"), max(floor, min(self._natural_data_width, room)))

    def viewportEvent(self, event) -> bool:
        if event.type() == QEvent.Type.Resize:  # the window, the splitter or a scroll bar changed it
            self._fit_data_column()
        return super().viewportEvent(event)


def _fit_pen(degree: int, color, width: float):
    """The pen of a fit curve (`FIT_STYLES`): the cubic one thinner, with fine dots."""
    if degree == 3:
        pen = pg.mkPen(color, width=width * FINE_DOTS_WIDTH)
        pen.setDashPattern(FINE_DOTS)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)  # a square cap would lengthen every dot into its gap
        return pen
    return pg.mkPen(color, width=width, style=FIT_STYLES[degree])


# The columns of slope and curvature at the center, empty for a fit that is not given.
# The exported fit results' column names (issue #142); p0 ... p3 and their errors: `_parameter_name`.
_FIT_COLUMN_NAMES = {
    "data": "Data", "series": "Series", "fit": "Fit", "n": "Points", "weighted": "Weighted",
    "through_points": "Through points", "r2": "R2", "r2_adjusted": "Adjusted R2", "reduced_chi2": "Reduced chi2",
    "q": "q", "curvature": "Curvature", "x_center": "Center x", "slope_center": "Slope at center",
    "slope_center_err": "Slope at center error", "curvature_center": "Curvature at center",
    "curvature_center_err": "Curvature at center error", "note": "Note",
}  # fmt: skip
_NO_CENTER = dict.fromkeys(("x_center", "slope_center", "slope_center_err", "curvature_center", "curvature_center_err"))


def _with_error(value, error) -> str:
    """A value with its error, or the value alone where the error is not known (a fit through its points)."""
    if value is None:
        return ""
    return format_value_with_error(value, error) if math.isfinite(error) and error > 0 else f"{value:.6g}"


def _degree(row: dict) -> int:
    return {"linear": 1, "quadratic": 2, "cubic": 3}[row["fit"]]

