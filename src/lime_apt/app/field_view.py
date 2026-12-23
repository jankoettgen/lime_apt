"""Field view: the electric field from charge state ratios, per element and pair (issue #47).

After Tegg, Stephenson, Cairney, Microsc. Microanal. 30 (2024) 466-475, doi:10.1093/mam/ozae047;
definitions, errors and limits are in docs/user_guide.md#field-method and in the explanation of the
view. This module only calls `lime_apt.analysis.charge_states` and `lime_apt.analysis.field` and
displays what they return, on `QThread`s (`_field_compute.py`: the detection and counts, and the
field maps); see "Code conventions" in CONTRIBUTING.md.

What it shows, for the pairs ticked in the table of the pairs the range file offers:

- the *results table*: CSR, log10 CSR and the field per pair, each with its error over events (the
  Poisson error of Tegg et al.'s equation 19 in the tooltip), never averaged over pairs or
  elements: different elements give different fields from the same volume;
- the *course*: the field along the measurement, in sections of equal numbers of events;
- the *detector map*: the field in bins of detector x and y, in sections of the measurement (a
  slider picks the section), on a color scale symmetric about the field of the whole measurement;
  a bin without an ion of the higher charge state is a bound (hatched, its limit in the tooltip), a
  bin with too few ions is light gray, a bin whose ratio lies outside the range of the field model
  is mid gray with a dash (issue #91), a bin without an ion is not drawn; or, with "View" (the
  `ProjectionControl` shared with the 3D PME view, issue #72), the same on the pixels of a top or
  side view of the reconstruction (`field_projection_map`), on equal scales;
- the *spectrum* around both charge states of the pair, with their ranges and, with a background,
  the sidebands it is estimated from: whether a sideband lies on a peak or a tail is seen here.

Computed settings (`FieldRequest`; each combination is computed once and cached): the ticked pairs
and their isotopes, the event selection, the background, the map's bin size and number of sections,
the number of sections of the course, and the species assignment (`dataset.effective_ranges`). The
tolerance of the detection is the key of the pairs (`PairsRequest`). Display only: field or log10
CSR, the pair and section shown, the color scale, the theme.

Computing starts when the tab is first shown (`ComputeWhenShownMixin`): the detection first, then
the ticked pairs (those without a warning at the start: a dimer is only a hint). A species
deselected in the species list or another range file starts both again.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from functools import partial

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QIcon,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from lime_apt.analysis.charge_states import TOLERANCE
from lime_apt.analysis.field import CSR_MAX, CSR_MIN, MIN_COUNTS
from lime_apt.app._color_levels_common import (
    LINEAR,
    SYMMETRIC,
    ColorLevelsControl,
    RangeColorBarItem,
    auto_half_width,
    auto_range,
)
from lime_apt.app._compute_when_shown import ComputeWhenShownMixin
from lime_apt.app._error_common import ErrorBanner
from lime_apt.app._explanation_common import CollapsibleExplanation
from lime_apt.app._field_compute import (
    CONFIDENCE,
    DEFAULT_PIXEL_SIZE,
    EVENTS_ALL,
    EVENTS_MULTIPLES,
    EVENTS_SINGLES,
    FieldRequest,
    FieldResult,
    FieldWorker,
    PairField,
    PairsRequest,
    PairsResult,
    PairsWorker,
    field_parts_key,
)
from lime_apt.app._field_selection import (
    has_hint,
    has_warning,
    isotope_label,
    notes_text,
    overlap_lines,
    pair_label,
    pair_spec,
    restrict_pair,
    suggested_isotopes,
    ticked_at_start,
    tolerance_line,
    total_counts,
)
from lime_apt.app._gl_volume_common import COLORMAPS
from lime_apt.app._layout_metrics import (
    PADDING,
    HeightForWidthVBoxLayout,
    PanelBackground,
    page_layout,
)
from lime_apt.app._number_fields import DoubleSpinBox, SpinBox
from lime_apt.app._plot_common import (
    DIVERGING_COLORMAPS,
    DepthAxisItem,
    ZoomAxisItem,
    add_map_hint,
    default_diverging_colormap,
    map_hint_text,
    on_theme_changed,
    pan_with_right_drag,
    reset_on_double_click,
    restyle_axes,
    restyle_view,
    set_depth_axis_label,
    set_map_hint,
    set_rubber_band_color,
    theme_color,
)
from lime_apt.app._plot_data import annotate_export, column_name
from lime_apt.app._plot_export import control_parameters, register_plot
from lime_apt.app._projection_control import DETECTOR, ProjectionControl
from lime_apt.app._projection_control import EXPLANATION as PROJECTION_EXPLANATION
from lime_apt.app._result_cache import (
    CachedRunMixin,
    result_cache_of,
    species_assignment_key,
)
from lime_apt.app._settings_group import (
    Part,
    SettingsPanel,
    differs,
    parts,
    plural,
    setting_part,
)
from lime_apt.app._stale_hint import StaleResultHint
from lime_apt.app._table_copy import install_table_copy
from lime_apt.app._tooltips import show_tooltip
from lime_apt.app._view_settings import ViewSettings
from lime_apt.core.number_format import format_number
from lime_apt.core.projection import SIDE, Projection

DEFAULT_BIN_SIZE = 8.0  # mm
DEFAULT_COURSE_SECTIONS = 20
DEFAULT_SIDEBAND_GAP = 0.3  # Da

QUANTITY_FIELD = "field"
QUANTITY_LOG_CSR = "log10_csr"

# The colors of the pairs in the course (the matplotlib "tab10" sequence), readable on both themes.
_PAIR_COLORS = [
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
    (140, 86, 75), (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207),
]  # fmt: skip

_SPECTRUM_TOOLTIP = (
    "The peaks of the pair with their ranges (blue) and, with a background, the sidebands "
    "(orange). Drag a rectangle to zoom in, Ctrl + mouse wheel to zoom in or out, also to the "
    "surroundings of the peaks (the spectrum is counted 2 Da beyond the ranges); drag with the right "
    "button to pan, below or "
    "beside an axis to zoom that axis alone. The wheel alone scrolls the view. Double-click resets to the ranges with some margin; "
    "double-click an axis resets only it."
)

_DISCLAIMER = (
    "Field after Tegg et al. 2024 (doi:10.1093/mam/ozae047): Kingham's post-ionization model, "
    "within about ±15 % of experiment, strictly for metals, and different for each element; atomic "
    "ions only. Absolute values are model values; differences are more reliable."
)

_EXPLANATION_SUMMARY = "Field from charge state ratios"
_EXPLANATION_DETAILS = """\
The field at the specimen surface is estimated from how often an element evaporates in two neighboring charge states. The charge state ratio CSR = N(higher) / N(lower) rises steeply with the field; Tegg et al. 2024 (Eq. 14) convert it into V/nm, separately for each element and pair. Atomic ions only.

Pairs. LIME finds element ions in the range file that occur in two charge states and lists them as pairs. Ticked pairs are computed. Choose isotopes so that both peaks are free of other ions. ⚠ marks an overlap that falsifies the count (another ion of the range file, an isobar, or a dimer that is ranged as a species). ⓘ marks a possible but negligible overlap; ≈ marks a range found only within the tolerance.

Results. CSR, log₁₀ CSR and field per pair, with errors from the spread over events (Poisson error in the tooltip). Values from different elements are not averaged: each element gives its own field.

Detector map (top left). Field per detector bin, by default colored around the value of the whole measurement; "Map colors" offers other diverging scales and sequential ones (viridis ...), which run from the lowest to the highest field shown. Hatched bins hold only an upper bound because too few ions of the higher charge state fell into them; light gray bins hold ions, but too few altogether; mid-gray bins with a dash have a ratio, but it lies outside the range of the field model (CSR 1e-4 to 1e4), so they have no field (with "log₁₀ CSR" shown they are colored, and hovering tells the two cases apart); bins without any ion are not drawn (the background shows). The slider picks a section of the measurement (sections of equal numbers of events); the depth range beside it runs from the 0.1 % to the 99.9 % quantile of the depths of its ions, so a few stray ions do not stretch it — they still belong to the section.

Map view. "Detector" (the default) is the map above. "Top (x–y)" and "Side" show the field on a projection of the reconstruction instead, over the whole measurement, in pixels of the pixel size in nm (default 5 nm; "Map bin" and "Map sections" apply to the detector map only): every ion of the pair counts in the pixel it projects onto, the charge state ratio is that of the summed counts of the pixel, and a pixel needs the same minimum count. These pixels are those of the 2D map of the 3D PME view at the same size (and at whole multiples of it: 2 nm here shares every edge with 1 nm there), so the two maps can be laid over each other. The detector map and a top view differ: the detector map bins the hit positions on the detector, the top view the reconstructed x and y, which the reconstruction scales with the depth.

""" + PROJECTION_EXPLANATION + """

Course (top right). Field along the measurement, in sections of equal numbers of events, each drawn at the mean depth of its ions below the top of the reconstruction (0 nm: the first ions, left; z of the reconstruction falls with the measurement, depth is minus z). Triangles are upper bounds.

Spectra (bottom). The peaks of the selected pair, higher charge state left, lower right, with their ranges and, if background is on, the sidebands, on a linear scale. Drag a rectangle to zoom in, Ctrl + mouse wheel to zoom in or out, also to the surroundings of the peaks (counted 2 Da beyond the ranges), and drag with the right button to pan; double-click returns to the first view. Use them to check that each range sits on its own peak and that no sideband lies on a neighboring peak or a tail.

Events. All ions, Singles only or Multiples only. Ions from multiple events are correlated, so their CSR can differ from single events. Exclude events with several ions of this element removes events in which the element appears more than once.

Background. Off by default. If on, the background is estimated from sidebands next to each range and subtracted; width and gap are set separately for both peaks. A warning appears if a sideband may contain another peak.
"""


@dataclass
class _ShownMap:
    """The map of a pair as it is drawn: the detector map in one of its sections, or the map of a
    projection (issue #72), with what the drawing and the hover text need of either."""

    result: object  # ChargeStateRatio, flat over the map's bins
    h_edges: np.ndarray
    v_edges: np.ndarray
    sections: int  # sections of the measurement (1 for a projection)
    section: int
    unit: str
    names: tuple[str, str]
    projection: Projection | None

    @property
    def shape(self) -> tuple[int, int]:
        return (self.h_edges.size - 1, self.v_edges.size - 1)

    def flat(self, ih: int, iv: int) -> int:
        return (ih * self.shape[1] + iv) * self.sections + self.section

    def grid(self, values) -> np.ndarray:
        return np.asarray(values).reshape((*self.shape, self.sections))[:, :, self.section]


# --- small drawing helpers ----------------------------------------------------------------------


def _notes_icon(warning: bool, hint: bool, tolerance: bool) -> QIcon:
    """The symbols of a pair's notes, side by side: an orange warning triangle, and blue circles
    for the hints -- "i" for a dimer, "≈" for 'by tolerance'. Drawn, not taken from a font."""
    size = 16
    gap = 3
    count = int(warning) + int(hint) + int(tolerance)
    if count == 0:
        return QIcon()
    pixmap = QPixmap(count * size + (count - 1) * gap, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    x = 0

    def circle(letter: str) -> None:
        painter.setBrush(QColor(60, 130, 210))
        painter.setPen(QPen(QColor(20, 60, 120), 1))
        painter.drawEllipse(QRectF(x + 0.5, 0.5, size - 1, size - 1))
        font = QFont()
        font.setPixelSize(12)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(QRectF(x, 0, size, size - 1), int(Qt.AlignmentFlag.AlignCenter), letter)

    if warning:
        painter.setBrush(QColor(240, 160, 20))
        painter.setPen(QPen(QColor(120, 70, 0), 1))
        painter.drawPolygon(QPolygonF([QPointF(x + size / 2, 1), QPointF(x + size - 1, size - 1.5), QPointF(x + 1, size - 1.5)]))
        painter.setPen(QPen(QColor(40, 20, 0), 1.6))
        painter.drawLine(QPointF(x + size / 2, 5.5), QPointF(x + size / 2, 10))
        painter.drawPoint(QPointF(x + size / 2, 12.3))
        x += size + gap
    if hint:
        circle("i")
        x += size + gap
    if tolerance:
        circle("≈")
    painter.end()
    return QIcon(pixmap)


def _format_value(value: float, spec: str) -> str:
    return "–" if not np.isfinite(value) else format(float(value), spec)


@dataclass
class _PairRow:
    """One row of the pair table: the pair, its ticks and what the row shows."""

    pair: object  # ChargeStatePair
    ticked: bool
    isotopes: set
    boxes: dict  # isotope -> QCheckBox


# --- the view -----------------------------------------------------------------------------------


class FieldView(ComputeWhenShownMixin, CachedRunMixin, QWidget):
    """The field from charge state ratios of one dataset; see the module docstring."""

    EXPORT_VIEW_TITLE = "Field"

    _COLUMNS = ("Use", "Element", "Pair", "Isotopes", "Higher peak (ions)", "Lower peak (ions)", "Notes")
    _RESULT_COLUMNS = ("Pair", "Isotopes", "Higher peak", "Lower peak", "CSR", "log₁₀ CSR", "Field (V/nm)")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._dataset = None
        self._init_cached_run()
        self._pairs = None  # the within-event pairs (a mixin attribute); this view needs none
        self._pairs_result: PairsResult | None = None
        self._result: FieldResult | None = None
        self._rows: list[_PairRow] = []
        # What the user chose per (element, lower charge): (ticked, isotopes). Kept over a new
        # detection (another tolerance, a species deselected) for the pairs still there.
        self._remembered: dict[tuple, tuple[bool, set]] = {}
        self._building = False
        self._scale_shown: tuple | None = None
        self._scale_center = 0.0
        self._hover_bin: tuple[int, int] | None = None

        self._no_ranges_label = QLabel(
            "No range file loaded. The field comes from the charge states of the ranged ions — "
            "load a range file to see it."
        )
        self._no_ranges_label.setWordWrap(True)
        self._no_ranges_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # --- computed settings ---
        self._tolerance_spin = DoubleSpinBox()
        self._tolerance_spin.setRange(0.0, 2.0)
        self._tolerance_spin.setDecimals(2)
        self._tolerance_spin.setSingleStep(0.05)
        self._tolerance_spin.setSuffix(" Da")
        self._tolerance_spin.setValue(TOLERANCE)
        self._tolerance_spin.setKeyboardTracking(False)
        self._tolerance_spin.setToolTip(
            "How far a range's bounds are widened to find the charge state of a range that holds no "
            "isotope of its element at any charge (a shifted mass calibration: the Al³⁺ range of a "
            "run lies 0.06 Da off 27/3 Da). Such a match is marked 'by tolerance' (≈). 0: the "
            "ranges as they are. A range with a match of its own is never changed by it."
        )
        self._tolerance_spin.valueChanged.connect(self._on_tolerance_changed)

        self._events_combo = QComboBox()
        self._events_combo.addItem("All ions", userData=EVENTS_ALL)
        self._events_combo.addItem("Singles only", userData=EVENTS_SINGLES)
        self._events_combo.addItem("Multiples only", userData=EVENTS_MULTIPLES)
        self._events_combo.setToolTip(
            "Which events the charge state ratio is counted in: all, only single events (one ion "
            "per pulse) or only multiple events. The spectrum always shows all ions. The ratio "
            "can be higher in multiple events."
        )
        self._events_combo.currentIndexChanged.connect(self._request_field)

        self._exclude_check = QCheckBox("Exclude events with several ions of this element")
        self._exclude_check.setToolTip(
            "Leave out the events that hold more than one ion of the element of a ticked pair "
            "(ions of the element alone, any charge or isotope): the charge states of one element "
            "in such an event are not independent. In some alloys most of the higher ratio of multiple "
            "events comes from events with several ions of one element."
        )
        self._exclude_check.toggled.connect(self._request_field)

        self._background_check = QCheckBox("Background")
        self._background_check.setToolTip(
            "Subtract a background under every range, estimated from two sidebands of the width "
            "and gap set here (separately for the peak of the higher and of the lower charge state), "
            "from the counts of both charge states. Its error is in the errors. "
            "The sidebands must hold background and nothing else: the check below lists other "
            "ranges and ions in them; a peak's own tail it cannot see, the spectrum shows it."
        )
        self._background_check.toggled.connect(self._on_background_toggled)

        def width_spin(peak: str) -> QDoubleSpinBox:
            spin = DoubleSpinBox()
            spin.setRange(0.0, 20.0)
            spin.setDecimals(3)
            spin.setSingleStep(0.05)
            spin.setSuffix(" Da")
            spin.setSpecialValueText("range width")
            spin.setKeyboardTracking(False)
            spin.setToolTip(
                f"Width of each sideband of the {peak} charge state's peak. 'range width': as wide as "
                "the range it belongs to."
            )
            spin.valueChanged.connect(self._on_background_settings_changed)
            return spin

        def gap_spin(peak: str) -> QDoubleSpinBox:
            spin = DoubleSpinBox()
            spin.setRange(0.0, 20.0)
            spin.setDecimals(3)
            spin.setSingleStep(0.05)
            spin.setSuffix(" Da")
            spin.setValue(DEFAULT_SIDEBAND_GAP)
            spin.setKeyboardTracking(False)
            spin.setToolTip(
                f"Distance between the {peak} charge state's range and its sidebands. A strong peak's "
                "own tail reaches far past its range (Al²⁺: more than 1 Da); a sideband on it "
                "subtracts too much. Set it for the two peaks separately."
            )
            spin.valueChanged.connect(self._on_background_settings_changed)
            return spin

        self._width_high_spin = width_spin("higher")
        self._gap_high_spin = gap_spin("higher")
        self._width_low_spin = width_spin("lower")
        self._gap_low_spin = gap_spin("lower")
        self._sideband_spins = (
            self._width_high_spin, self._gap_high_spin, self._width_low_spin, self._gap_low_spin,
        )  # fmt: skip

        self._bin_spin = DoubleSpinBox()
        self._bin_spin.setRange(0.5, 40.0)
        self._bin_spin.setDecimals(1)
        self._bin_spin.setSingleStep(1.0)
        self._bin_spin.setSuffix(" mm")
        self._bin_spin.setValue(DEFAULT_BIN_SIZE)
        self._bin_spin.setKeyboardTracking(False)
        self._bin_spin.setToolTip(
            f"Size of the square bins of the detector map. A bin needs {MIN_COUNTS} ions in both "
            "peaks together: with a rare charge state few bins reach that, so a map needs large bins "
            "(a few thousand ions in all: bins of several mm)."
        )
        self._bin_spin.valueChanged.connect(self._request_field)

        self._map_sections_spin = SpinBox()
        self._map_sections_spin.setRange(1, 50)
        self._map_sections_spin.setKeyboardTracking(False)
        self._map_sections_spin.setToolTip(
            "Number of sections of the measurement (equal numbers of events) the detector map is "
            "made in; the slider below the map picks one. 1: the whole measurement. Every section "
            "has fewer ions, so fewer bins reach the minimum."
        )
        self._map_sections_spin.valueChanged.connect(self._request_field)

        self._course_sections_spin = SpinBox()
        self._course_sections_spin.setRange(2, 200)
        self._course_sections_spin.setValue(DEFAULT_COURSE_SECTIONS)
        self._course_sections_spin.setKeyboardTracking(False)
        self._course_sections_spin.setToolTip(
            "Number of sections (equal numbers of events) the field along the measurement is "
            "shown in. A section needs the minimum count of ions to get a value."
        )
        self._course_sections_spin.valueChanged.connect(self._request_field)

        # The map: the detector map (the default) or a projection of the reconstruction (issue #72),
        # with the same controls as the 2D map of the 3D PME view.
        self._projection = ProjectionControl(self, detector=True)
        self._projection.changed.connect(self._on_projection_changed)
        self._pixel_spin = DoubleSpinBox(self)
        self._pixel_spin.setRange(0.1, 100.0)
        self._pixel_spin.setDecimals(2)
        self._pixel_spin.setSingleStep(0.5)
        self._pixel_spin.setSuffix(" nm")
        self._pixel_spin.setValue(DEFAULT_PIXEL_SIZE)
        self._pixel_spin.setKeyboardTracking(False)
        self._pixel_spin.setToolTip(
            f"Size of the square pixels of the top and side views (nm); a pixel needs {MIN_COUNTS} ions in "
            "both peaks together, summed along the direction of view. The pixels are those of the 3D "
            "PME view's 2D map of the same size."
        )
        self._pixel_spin.valueChanged.connect(self._request_field)

        # --- display settings (compute nothing) ---
        self._show_combo = QComboBox()
        self._show_combo.addItem("Field (V/nm)", userData=QUANTITY_FIELD)
        self._show_combo.addItem("log₁₀ CSR", userData=QUANTITY_LOG_CSR)
        self._show_combo.setToolTip(
            "The quantity of the course and the map: the field in V/nm, or log10 of the charge "
            "state ratio, which needs no model and no coefficients."
        )
        self._show_combo.currentIndexChanged.connect(self._render)

        # How the map is colored: a diverging scale, symmetric about the field of the whole
        # measurement (the default, the theme's), or a sequential one from the lowest to the highest
        # field shown. The scales are those the Saxey view and the 3D views offer. Display only: it
        # recolors the map and changes no computed setting.
        self._colormap_combo = QComboBox()
        self._colormap_combo.addItems([*DIVERGING_COLORMAPS, *COLORMAPS])
        self._colormap_combo.insertSeparator(len(DIVERGING_COLORMAPS))
        self._colormap_combo.setCurrentText(default_diverging_colormap())
        # True once the user picks a scale (`activated` fires only on a user's choice); until then
        # the scale follows the theme's default (`_apply_theme`).
        self._colormap_chosen = False
        self._colormap_combo.setToolTip(
            "Color scale of the detector map. The first group is diverging, symmetric about the "
            "field of the whole measurement: above it one color, below the other (default: berlin in "
            "the dark theme, RdBu_r in the light one; a scale chosen here stays when the theme "
            "changes). The second group is sequential, from the lowest to the highest value shown "
            "(the range that holds 99 % of the bins): low field dark or cold, high field light or "
            "warm. Changes only the colors, nothing is recomputed."
        )
        self._colormap_combo.currentIndexChanged.connect(self._on_colormap_changed)
        self._colormap_combo.activated.connect(self._on_colormap_chosen)

        self._pair_combo = QComboBox()
        self._pair_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._pair_combo.setMinimumContentsLength(10)
        self._pair_combo.setToolTip("The ticked pair whose detector map and spectrum are shown.")
        self._pair_combo.currentIndexChanged.connect(self._render)

        # The settings changed most often stay in one row; the others sit in collapsible groups below
        # it (issue #113, `_settings_group`), closed until opened. A group's controls are laid out in
        # the rows built here; the panel is made after the color fields have joined them.
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Events:"))
        controls.addWidget(self._events_combo)
        controls.addWidget(QLabel("Show:"))
        controls.addWidget(self._show_combo)
        controls.addWidget(QLabel("Pair:"))
        controls.addWidget(self._pair_combo)
        charge_row = QHBoxLayout()
        charge_row.addWidget(QLabel("Tolerance:"))
        charge_row.addWidget(self._tolerance_spin)
        charge_row.addWidget(self._exclude_check)
        background_row = QHBoxLayout()
        background_row.addWidget(self._background_check)
        background_row.addWidget(QLabel("Higher peak, sideband width:"))
        background_row.addWidget(self._width_high_spin)
        background_row.addWidget(QLabel("gap:"))
        background_row.addWidget(self._gap_high_spin)
        background_row.addWidget(QLabel("Lower peak, sideband width:"))
        background_row.addWidget(self._width_low_spin)
        background_row.addWidget(QLabel("gap:"))
        background_row.addWidget(self._gap_low_spin)
        map_row = QHBoxLayout()
        map_row.addWidget(QLabel("Map colors:"))
        map_row.addWidget(self._colormap_combo)
        self._projection.add_to(map_row)
        map_row.addWidget(QLabel("Map bin:"))
        map_row.addWidget(self._bin_spin)
        map_row.addWidget(QLabel("Pixel:"))
        map_row.addWidget(self._pixel_spin)
        map_row.addWidget(QLabel("Map sections:"))
        map_row.addWidget(self._map_sections_spin)
        map_row.addWidget(QLabel("Course sections:"))
        map_row.addWidget(self._course_sections_spin)

        # Remembered across sessions (`_view_settings`): the computed settings and the display
        # settings of the row. Not the ticked pairs and their isotopes, the pair shown, the section
        # shown or the color range: they depend on the dataset and its ranges.
        self._view_settings = ViewSettings(self)
        for key, widget in (
            ("tolerance", self._tolerance_spin), ("events", self._events_combo),
            ("exclude_several", self._exclude_check), ("background", self._background_check),
            ("sideband_width_higher", self._width_high_spin), ("sideband_gap_higher", self._gap_high_spin),
            ("sideband_width_lower", self._width_low_spin), ("sideband_gap_lower", self._gap_low_spin),
            ("map_bin", self._bin_spin), ("map_sections", self._map_sections_spin),
            ("course_sections", self._course_sections_spin), ("show", self._show_combo),
            ("pixel_size", self._pixel_spin),
        ):  # fmt: skip
            self._view_settings.add_control(key, widget)
        self._projection.register(self._view_settings)
        self._view_settings.add_value(
            "colormap", self._chosen_colormap, self._apply_chosen_colormap, self._colormap_problem,
            [self._colormap_combo.activated], controls=[self._colormap_combo],
        )  # fmt: skip
        controls.addWidget(self._view_settings.reset_button())
        controls.addStretch()
        for spin in self._sideband_spins:
            spin.setEnabled(False)
        self._update_map_controls()

        self._disclaimer_label = QLabel(_DISCLAIMER)
        self._disclaimer_label.setWordWrap(True)
        self._disclaimer_label.setObjectName("fieldDisclaimer")
        self._conflicts_label = QLabel()
        self._conflicts_label.setWordWrap(True)
        self._conflicts_label.setTextFormat(Qt.TextFormat.RichText)
        self._conflicts_label.setVisible(False)
        self._conflicts_background = PanelBackground(self._conflicts_label, None)  # a notice, when there is one
        self._error_banner = ErrorBanner()
        self._explanation_label = CollapsibleExplanation(_EXPLANATION_SUMMARY, _EXPLANATION_DETAILS)
        self._explanation_label.set_code_reference("Field")
        self._stale_hint = StaleResultHint(self)
        self._stale_hint.cancel_requested.connect(self.cancel_running)

        # --- the displays (inside a scroll area: the view's minimum size stays small) ---
        self._pairs_table = QTableWidget(0, len(self._COLUMNS))
        install_table_copy(self._pairs_table)  # Ctrl+C / Copy: the selected cells as text (issue #118)
        self._pairs_table.setHorizontalHeaderLabels(list(self._COLUMNS))
        self._pairs_table.verticalHeader().setVisible(False)
        self._pairs_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._pairs_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._pairs_table.horizontalHeader().setStretchLastSection(True)
        self._pairs_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self._pairs_table.setMinimumHeight(60)
        self._pairs_table.itemChanged.connect(self._on_pair_item_changed)
        for column, text in (
            (0, "Tick to compute this pair. Pairs without an overlap are ticked at the start."),
            (
                3,
                (
                    "The isotopes the pair is computed on. Numerator and denominator always use "
                    "the same ones. The proposal is the isotope with the fewest overlaps."
                ),
            ),
            (4, "Ions in the ranges of the higher charge state (n+1) on the chosen isotopes."),
            (5, "Ions in the ranges of the lower charge state (n) on the chosen isotopes."),
            (
                6,
                (
                    "Warning symbol: overlaps flagged on the peaks of the chosen isotopes. ≈: "
                    "found by tolerance. Hover for details."
                ),
            ),
        ):
            self._pairs_table.horizontalHeaderItem(column).setToolTip(text)

        self._result_note = QLabel()
        self._result_note.setWordWrap(True)
        self._results_table = QTableWidget(0, len(self._RESULT_COLUMNS))
        install_table_copy(self._results_table)  # Ctrl+C / Copy: the selected cells as text (issue #118)
        self._results_table.setHorizontalHeaderLabels(list(self._RESULT_COLUMNS))
        self._results_table.verticalHeader().setVisible(False)
        self._results_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._results_table.horizontalHeader().setStretchLastSection(False)
        self._results_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self._results_table.setMinimumHeight(60)

        self._message_label = QLabel()
        self._message_label.setWordWrap(True)
        self._message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._message_label.setVisible(False)

        self._course_plot = pg.PlotWidget(axisItems={"bottom": DepthAxisItem("bottom")})
        self._course_plot.setMinimumSize(QSize(260, 200))
        set_depth_axis_label(self._course_plot)
        self._course_plot.setMenuEnabled(False)
        self._course_plot.hideButtons()
        # The names of the pairs stand in a line above the plot, not in it: a legend inside the plot
        # lies on some of the points, whichever corner it is put in, since the course may be anywhere.
        self._course_legend_label = QLabel()
        self._course_legend_label.setWordWrap(True)
        self._course_legend_label.setTextFormat(Qt.TextFormat.RichText)
        self._course_legend_label.setVisible(False)
        self._course_box = QWidget()
        course_layout = QVBoxLayout(self._course_box)
        course_layout.setContentsMargins(0, 0, 0, 0)
        course_layout.setSpacing(2)
        course_layout.addWidget(self._course_legend_label)
        course_layout.addWidget(self._course_plot, 1)

        self._map_plot = pg.PlotWidget()
        self._map_plot.setMinimumSize(QSize(260, 240))
        self._map_plot.setLabel("bottom", "detector x (mm)")
        self._map_plot.setLabel("left", "detector y (mm)")
        self._map_plot.setMenuEnabled(False)
        self._map_plot.hideButtons()
        self._map_plot.setAspectLocked(True)
        view_box = self._map_plot.getViewBox()
        view_box.setMouseEnabled(x=False, y=False)
        self._empty_image = pg.ImageItem()
        self._empty_image.setZValue(-1)
        self._map_plot.addItem(self._empty_image)
        self._map_image = pg.ImageItem()
        self._map_plot.addItem(self._map_image)
        self._hatch_item = pg.PlotCurveItem(connect="pairs")
        self._hatch_item.setZValue(2)
        self._map_plot.addItem(self._hatch_item)
        # a dash across every bin with a ratio but no field (outside the field model, issue #91)
        self._outside_item = pg.PlotCurveItem(connect="pairs")
        self._outside_item.setZValue(2)
        self._map_plot.addItem(self._outside_item)
        self._hover_item = pg.PlotCurveItem()
        self._hover_item.setZValue(5)
        self._map_plot.addItem(self._hover_item)
        self._map_hint = add_map_hint(self._map_plot)

        self._color_bar = RangeColorBarItem(
            colorMap=pg.colormap.get(self._colormap_combo.currentText(), source="matplotlib"),
            colorMapMenu=False,
        )
        self._color_bar.setImageItem(self._map_image, insert_in=self._map_plot.getPlotItem())
        self._color_levels = ColorLevelsControl(self._color_bar, self)
        self._color_levels.add_to(map_row)
        self._color_levels.set_scale(SYMMETRIC, center=0.0)
        self._build_settings_panel(controls, charge_row, background_row, map_row)

        self._section_slider = QSlider(Qt.Orientation.Horizontal)
        self._section_slider.setToolTip("The section of the measurement the detector map shows.")
        self._section_slider.valueChanged.connect(self._render_map)
        self._section_label = QLabel()
        self._bin_label = QLabel("Hover over a bin for its numbers.")
        self._bin_label.setWordWrap(True)

        # Linear counts, freely zoomable like the mass spectrum: the spectrum is counted 2 Da beyond
        # the ranges, so the view can be zoomed out to the surroundings of the peaks. The first view
        # (the ranges with some margin) comes back on a double-click (`_reset_spectrum`).
        self._spectrum_initial: dict = {}  # plot -> (low, high, counts at most) of the first view
        self._spectrum_window_shown: dict = {}  # plot -> the `SpectrumWindow` drawn in it
        self._spectrum_high = self._make_spectrum_plot()
        self._spectrum_low = self._make_spectrum_plot()
        for plot in (self._course_plot, self._map_plot, self._spectrum_high, self._spectrum_low):
            for name in ("bottom", "left"):
                plot.getAxis(name).enableAutoSIPrefix(False)
        self._spectrum_high.setLabel("left", "higher charge state (ions)")
        self._spectrum_low.setLabel("left", "lower charge state (ions)")

        self._map_plot.scene().sigMouseMoved.connect(self._on_map_mouse_moved)
        self._map_plot.viewport().installEventFilter(self)

        self._map_box = QWidget()
        map_layout = QVBoxLayout(self._map_box)
        map_layout.setContentsMargins(0, 0, 0, 0)
        map_layout.addWidget(self._map_plot, 1)
        slider_row = QHBoxLayout()
        slider_row.addWidget(self._section_slider, 1)
        slider_row.addWidget(self._section_label)
        map_layout.addLayout(slider_row)
        map_layout.addWidget(self._bin_label)

        self._scroll_body = QWidget()
        body = QVBoxLayout(self._scroll_body)
        body.setContentsMargins(0, 0, 0, 0)
        pairs_caption = QLabel("Charge state pairs offered by the range file")
        pairs_caption.setStyleSheet("font-weight: bold;")
        results_caption = QLabel("Results")
        results_caption.setStyleSheet("font-weight: bold;")
        body.addWidget(pairs_caption)
        body.addWidget(self._pairs_table)
        body.addWidget(results_caption)
        body.addWidget(self._result_note)
        body.addWidget(self._results_table)
        body.addWidget(self._message_label)
        grid = QGridLayout()
        grid.addWidget(self._map_box, 0, 0)
        grid.addWidget(self._course_box, 0, 1)
        grid.addWidget(self._spectrum_high, 1, 0)
        grid.addWidget(self._spectrum_low, 1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        body.addLayout(grid)
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidget(self._scroll_body)
        self._scroll.setMinimumSize(QSize(120, 120))
        self._scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._content = QWidget()
        content_layout = HeightForWidthVBoxLayout(self._content)  # the disclaimer wraps (issue #153)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.addWidget(self._settings_panel)
        content_layout.addWidget(self._error_banner)
        content_layout.addWidget(self._conflicts_label)
        content_layout.addWidget(self._disclaimer_label)
        content_layout.addWidget(self._explanation_label)
        content_layout.addWidget(self._scroll, 1)

        layout = page_layout(self)
        layout.addWidget(self._no_ranges_label)
        layout.addWidget(self._content, 1)
        self._no_ranges_label.setVisible(False)
        self._content.setVisible(False)

        on_theme_changed(self._apply_theme)
        self._apply_theme()
        self._render()
        # The course's legend stands above the plot (a QLabel): in the export it is the title.
        register_plot(self, self._course_plot, "Field course", caption=self._course_legend_text)
        # A projection's map keeps equal scales in the export (issue #72); the detector map stays square.
        # One plot for both: its name says neither ("Detector map" named a top or side map too, issue #118);
        # the parameters record the view ("Map view").
        register_plot(
            self, self._map_plot, "Field map", square=True, hidden_items=self._map_hidden_items,
            parameters=self._map_parameters, aspect_locked=self._map_is_projection,
        )  # fmt: skip
        register_plot(self, self._spectrum_high, "Spectrum, higher charge state", parameters=self._spectrum_parameters)
        register_plot(self, self._spectrum_low, "Spectrum, lower charge state", parameters=self._spectrum_parameters)
        self._view_settings.restore()

    # --- settings groups (issue #113) -------------------------------------------------------

    def _build_settings_panel(self, main_row, charge_row, background_row, map_row) -> None:
        """The row of the settings changed most often, and the collapsible groups of the others."""
        self._settings_panel = SettingsPanel(type(self).__name__, self)
        self._settings_panel.set_main_row(main_row)
        self._settings_panel.follow(self._view_settings)
        self._settings_panel.add_group(
            "charge_states", "Charge states", self._charge_states_summary, [charge_row],
            help_text="How charge states are matched (the tolerance) and which events count.",
            watch=[self._tolerance_spin, self._exclude_check],
        )  # fmt: skip
        self._settings_panel.add_group(
            "background", "Background", self._background_summary, [background_row],
            help_text="Background subtraction under the peaks, with the sidebands it estimates it from.",
            watch=[self._background_check, *self._sideband_spins],
        )  # fmt: skip
        self._settings_panel.add_group(
            "map", "Map and course", self._map_summary, [map_row],
            help_text="How the map is made and colored, and into how many sections the course is cut.",
            watch=[
                self._colormap_combo, self._colormap_combo.activated, self._projection.view_combo, self._projection.theta_spin, self._bin_spin,
                self._pixel_spin, self._map_sections_spin, self._course_sections_spin,
                self._color_levels.levels_changed,
            ],
        )  # fmt: skip

    def settings_groups(self):
        """The collapsible settings groups, in the order shown."""
        return self._settings_panel.groups()

    def _charge_states_summary(self) -> list[Part]:
        settings = self._view_settings
        return [
            Part(f"tolerance {self._tolerance_spin.text()}", differs(settings, "tolerance")),
            Part(
                "events with several ions of an element left out"
                if self._exclude_check.isChecked()
                else "no events left out",
                differs(settings, "exclude_several"),
            ),
        ]

    def _background_summary(self) -> list[Part]:
        settings = self._view_settings
        on = self._background_check.isChecked()
        # Off: the sidebands do nothing; a set away from its default is still a stored choice.
        return parts(
            Part("on", True) if on else Part("off"),
            setting_part(
                settings, ("sideband_width_higher", "sideband_gap_higher"),
                f"higher peak: sidebands {self._width_high_spin.text()}, gap {self._gap_high_spin.text()}", active=on,
            ),
            setting_part(
                settings, ("sideband_width_lower", "sideband_gap_lower"),
                f"lower peak: sidebands {self._width_low_spin.text()}, gap {self._gap_low_spin.text()}", active=on,
            ),
        )  # fmt: skip

    def _map_summary(self) -> list[Part]:
        settings = self._view_settings
        view = self._projection.view()
        text = self._projection.view_combo.currentText()
        if view == SIDE:
            text += f" {self._projection.theta_spin.text()}"
        detector = view == DETECTOR
        result = parts(
            setting_part(settings, ("projection_view", "projection_theta") if view == SIDE else "projection_view", text),
            setting_part(settings, "projection_theta", f"θ {self._projection.theta_spin.text()}", active=False)
            if view != SIDE else None,
            setting_part(settings, "map_bin", f"{self._bin_spin.text()} bins", active=detector),
            setting_part(settings, "map_sections", plural(self._map_sections_spin.value(), "section"), active=detector),
            setting_part(settings, "pixel_size", f"pixels {self._pixel_spin.text()}", active=not detector),
            setting_part(
                settings, "course_sections", f"course {plural(self._course_sections_spin.value(), 'section')}"
            ),
            setting_part(settings, "colormap", self._colormap_combo.currentText()),
        )  # fmt: skip
        if not self._color_levels.is_auto():
            result.append(Part("color range set", True))
        return result

    def _chosen_colormap(self) -> str | None:
        """The color scale the user chose, None while it follows the theme."""
        return self._colormap_combo.currentText() if self._colormap_chosen else None

    def _apply_chosen_colormap(self, name: str | None) -> None:
        self._colormap_chosen = name is not None
        self._colormap_combo.setCurrentText(name if name is not None else default_diverging_colormap())

    def _colormap_problem(self, name) -> str | None:
        return None if isinstance(name, str) and name and self._colormap_combo.findText(name) >= 0 else "no such color scale"

    # --- export (issue #27) -----------------------------------------------------------------

    def plot_parameters(self) -> dict:
        """The settings that determine the plots (`_plot_export`): those the shown result was
        computed with (its request), not the controls, which may already show a newer choice."""
        parameters = control_parameters([("Tolerance", self._tolerance_spin), ("Show", self._show_combo)])
        result = self._result
        if result is None:
            parameters["pairs"] = []
            return parameters
        request = result.request
        parameters["pairs"] = [
            {
                "element": element,
                "lower charge": n_low,
                "isotopes": list(isotopes),
                "lower-charge ranges [Da]": self._range_bounds(low),
                "higher-charge ranges [Da]": self._range_bounds(high),
            }
            for element, n_low, isotopes, low, high in request.pairs
        ]
        parameters["Events"] = {EVENTS_ALL: "all ions", EVENTS_SINGLES: "singles only", EVENTS_MULTIPLES: "multiples only"}.get(request.events, request.events)
        parameters["Exclude events with several ions of this element"] = request.exclude_several
        if request.background is None:
            parameters["Background"] = False
        else:
            width_high, gap_high, width_low, gap_low = request.background
            parameters["Background"] = {
                "higher peak, sideband width [Da]": width_high,
                "higher peak, gap [Da]": gap_high,
                "lower peak, sideband width [Da]": width_low,
                "lower peak, gap [Da]": gap_low,
            }
        projection = request.projection()
        if projection is None:
            parameters["Map view"] = "detector"
            parameters["Map bin [mm]"] = request.bin_size
            parameters["Map sections"] = request.map_sections
        else:
            parameters["Map view"] = projection.describe()
            if projection.view == "side":
                parameters["θ [°]"] = projection.theta
            parameters["Pixel size [nm]"] = request.pixel_size
        parameters["Course sections"] = request.course_sections
        parameters["minimum ions per bin"] = MIN_COUNTS
        parameters["confidence of the errors"] = CONFIDENCE
        return parameters

    def _range_bounds(self, indices) -> list:
        """The ranges a pair names by number, as `[lower, upper]` in Da of the ranges in use."""
        ranges = self._dataset.effective_ranges if self._dataset is not None else None
        if ranges is None:
            return list(indices)
        return [[float(ranges.range_lower[i]), float(ranges.range_upper[i])] for i in indices]

    def _course_legend_text(self) -> str:
        return "" if self._course_legend_label.isHidden() else self._course_legend_label.text()

    def _map_hidden_items(self) -> list:
        return [self._hover_item]

    def _map_is_projection(self) -> bool:
        """Whether the map on display is that of a projection (exported on equal scales)."""
        return self._result is not None and self._result.request.projection() is not None

    def _map_parameters(self) -> dict:
        parameters = self.plot_parameters()
        parameters.update(control_parameters([("Pair", self._pair_combo), ("Map colors", self._colormap_combo)]))
        parameters["section shown"] = self._section_label.text()
        return parameters

    def _spectrum_parameters(self) -> dict:
        parameters = self.plot_parameters()
        parameters.update(control_parameters([("Pair", self._pair_combo)]))
        parameters["ions"] = "all ions (the event selection applies to the ratio, not to the spectrum)"
        return parameters

    # --- dataset, requests ------------------------------------------------------------------

    def set_dataset(self, dataset) -> None:
        self._dataset = dataset
        self._forget_requests()
        has_ranges = dataset.ranges is not None
        self._no_ranges_label.setVisible(not has_ranges)
        self._content.setVisible(has_ranges)
        self._pairs_result = None
        self._result = None
        self._remembered = {}
        self._forget_deferred_computations()
        self._color_levels.reset_to_auto()
        self._scale_shown = None
        self._fill_pairs_table()
        self._render()
        if has_ranges:
            self._request_pairs()

    def refresh_species_selection(self) -> None:
        """The species selection changed: the ranges in use are others, so the pairs are detected
        anew (called by `main_window.py`)."""
        if self._dataset is None or self._dataset.ranges is None:
            return
        self._request_pairs()

    def _ranges_key(self) -> tuple | None:
        return species_assignment_key(self._dataset.effective_ranges)

    def _request_pairs(self, *_args) -> None:
        if self._dataset is None or self._dataset.ranges is None:
            return
        if self._shown_or_deferred("_request_pairs"):
            self._request_pairs_now()

    def _request_pairs_now(self) -> None:
        request = PairsRequest(self._tolerance_spin.value(), self._ranges_key())
        ranges = self._dataset.effective_ranges
        epos = self._dataset.epos
        self._error_banner.clear()
        self._request(request.key, lambda: PairsWorker(epos, ranges, request, self))

    def _request_field(self, *_args) -> None:
        """A field result for the ticked pairs and the settings is wanted: now if the tab is shown,
        else at the next showing."""
        if self._dataset is None or self._dataset.ranges is None or self._pairs_result is None:
            return
        if self._building:
            return
        if self._shown_or_deferred("_request_field"):
            self._request_field_now()

    def _selected_pairs(self) -> list:
        """The ticked pairs restricted to their chosen isotopes, in table order; a pair with nothing
        left for the choice is not among them."""
        result = self._pairs_result
        chosen = []
        for row in self._rows:
            if row.ticked:
                restricted = restrict_pair(row.pair, result.states, row.isotopes)
                if restricted is not None:
                    chosen.append(restricted)
        return chosen

    def _current_request(self, pairs) -> FieldRequest:
        background = None
        if self._background_check.isChecked():
            background = tuple(float(spin.value()) for spin in self._sideband_spins)
        projection = self._projection.projection()
        return FieldRequest(
            pairs=tuple(pair_spec(p) for p in pairs),
            events=self._events_combo.currentData(),
            exclude_several=self._exclude_check.isChecked(),
            background=background,
            bin_size=float(self._bin_spin.value()),
            map_sections=self._map_sections_spin.value(),
            course_sections=self._course_sections_spin.value(),
            ranges_key=self._ranges_key(),
            map_view=DETECTOR if projection is None else projection.view,
            theta=0.0 if projection is None else projection.theta,
            pixel_size=float(self._pixel_spin.value()),
        )

    def _parts_key(self, key):
        """Field results with the same settings but another map share the whole measurement and
        the course (`field_parts_key`, `FieldParts`)."""
        return field_parts_key(key)

    def _request_field_now(self) -> None:
        result = self._pairs_result
        if result is None or result.ranges_key != self._ranges_key():
            return  # the detection of the ranges now in use is on its way
        pairs = self._selected_pairs()
        self._error_banner.clear()
        if not pairs:
            self._wanted = None
            self._queued = None
            self._result = None
            self._render()
            self._refresh_stale_hint()
            return
        request = self._current_request(pairs)
        ranges = self._dataset.effective_ranges
        epos = self._dataset.epos
        key = request.key
        parts = self._shared_parts(result_cache_of(self._dataset), key)
        self._cancel_map_superseded(key)
        self._request(key, lambda: FieldWorker(epos, ranges, request, pairs, self, parts=parts))

    def _cancel_map_superseded(self, key: tuple) -> None:
        """Another map of the same settings (another view, θ or pixel size; issue #72): a running
        computation of only a map -- it started from shared parts -- is cancelled, as in the 3D
        views, so turning θ step by step does not compute every angle passed. A computation that
        also does the whole measurement and the course runs on and is cached (`_result_cache`)."""
        running = self._running
        worker = self._worker
        if running is None or worker is None or running.key == key or getattr(worker, "parts", None) is None:
            return
        if field_parts_key(running.key) == field_parts_key(key) and running.key[-1] != key[-1]:
            self.cancel_running()

    def _display(self, job, result) -> None:
        super()._display(job, result)
        if job.key[0] == "field-pairs":
            self._request_field()  # the detection is shown: compute the ticked pairs

    def _restore_controls(self, key: tuple) -> None:
        """Set the computed settings back to those of `key` (the result on display), without
        recomputing."""
        widgets = (
            self._tolerance_spin, self._events_combo, self._exclude_check, self._background_check,
            *self._sideband_spins, self._bin_spin, self._map_sections_spin, self._course_sections_spin,
            self._pixel_spin,
        )  # fmt: skip
        for widget in widgets:
            widget.blockSignals(True)
        try:
            if key[0] == "field-pairs":
                self._tolerance_spin.setValue(key[1])
            elif key[0] == "field":
                _, _specs, events, exclude, background, bin_size, map_sections, course_sections, *_rest = key
                map_key = key[-1]
                if map_key[0] == DETECTOR:
                    self._projection.set_choice(DETECTOR, self._projection.theta())
                else:
                    *projection_key, pixel_size = map_key
                    theta = projection_key[1] if len(projection_key) > 1 else self._projection.theta()
                    self._projection.set_choice(projection_key[0], theta)
                    self._pixel_spin.setValue(pixel_size)
                self._update_map_controls()
                self._events_combo.setCurrentIndex(self._events_combo.findData(events))
                self._exclude_check.setChecked(exclude)
                self._background_check.setChecked(background is not None)
                for spin, value in zip(self._sideband_spins, background or (), strict=False):
                    spin.setValue(value)
                for spin in self._sideband_spins:
                    spin.setEnabled(background is not None)
                self._bin_spin.setValue(bin_size)
                self._map_sections_spin.setValue(map_sections)
                self._course_sections_spin.setValue(course_sections)
        finally:
            for widget in widgets:
                widget.blockSignals(False)
        self._view_settings.save()  # remember what is shown again, not the cancelled choice
        self._error_banner.clear()

    def _cache_form(self, key: tuple, result):
        return result

    def _show_result(self, key: tuple, result) -> None:
        if key[0] == "field-pairs":
            self._pairs_result = result
            self._fill_pairs_table()
        else:
            self._result = result
            self._render()

    def _clear_result(self, key: tuple) -> None:
        """Remove what the failed computation of `key` would have replaced, before the failure is
        reported (`CachedRunMixin`, issue #137): the field, and for a failed detection the pairs
        too (the choices made in the table are remembered and come back with the next detection)."""
        if key[0] == "field-pairs":
            self._pairs_result = None
            self._fill_pairs_table()
        self._result = None
        self._render()

    def _on_failed(self, message: str) -> None:
        self._error_banner.show_error("Failed to compute the field", message)

    def _on_tolerance_changed(self, *_args) -> None:
        self._request_pairs()

    def _on_background_toggled(self, checked: bool) -> None:
        for spin in self._sideband_spins:
            spin.setEnabled(checked)
        self._request_field()

    def _on_background_settings_changed(self, *_args) -> None:
        if self._background_check.isChecked():
            self._request_field()

    def _update_map_controls(self) -> None:
        """Map bin and sections for the detector map, the pixel size for a projection."""
        detector = self._projection.view() == DETECTOR
        self._bin_spin.setEnabled(detector)
        self._map_sections_spin.setEnabled(detector)
        self._pixel_spin.setEnabled(not detector)

    def _on_projection_changed(self) -> None:
        self._update_map_controls()
        self._request_field()

    # --- the pair table ---------------------------------------------------------------------

    def _remember(self) -> None:
        for row in self._rows:
            self._remembered[(row.pair.element, row.pair.n_low)] = (row.ticked, set(row.isotopes))

    def _fill_pairs_table(self) -> None:
        """Rebuild the table of pairs from the detection on hand (empty without one). Choices made
        before for a pair still offered stay; new pairs get the proposal."""
        self._building = True
        try:
            self._pairs_table.setRowCount(0)
            self._rows = []
            result = self._pairs_result
            if result is None:
                return
            for pair in result.pairs:
                key = (pair.element, pair.n_low)
                remembered = self._remembered.get(key)
                if remembered is not None and remembered[1] <= set(pair.isotopes):
                    ticked, isotopes = remembered
                else:
                    isotopes = set(suggested_isotopes(pair, result.states))
                    ticked = ticked_at_start(pair, result.states, result.range_counts, result.compositions, isotopes)
                self._add_pair_row(pair, ticked, set(isotopes))
            self._pairs_table.resizeColumnsToContents()
            self._fit_table_height(self._pairs_table)
        finally:
            self._building = False
        self._remember()

    def _add_pair_row(self, pair, ticked: bool, isotopes: set) -> None:
        table = self._pairs_table
        row = table.rowCount()
        table.insertRow(row)
        use = QTableWidgetItem()
        use.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
        use.setCheckState(Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)
        table.setItem(row, 0, use)
        table.setItem(row, 1, QTableWidgetItem(pair.element))
        table.setItem(row, 2, QTableWidgetItem(pair.csr_label))
        box_widget = QWidget()
        box_layout = QHBoxLayout(box_widget)
        box_layout.setContentsMargins(4, 0, 4, 0)
        boxes = {}
        for isotope in pair.isotopes:
            box = QCheckBox(isotope_label(isotope, pair.element), box_widget)
            box.setChecked(isotope in isotopes)
            box.toggled.connect(self._on_isotope_toggled)
            box_layout.addWidget(box)
            boxes[isotope] = box
        table.setCellWidget(row, 3, box_widget)
        for column in (4, 5, 6):
            table.setItem(row, column, QTableWidgetItem())
        self._rows.append(_PairRow(pair, ticked, set(isotopes), boxes))
        self._update_pair_row(row)

    def _update_pair_row(self, index: int) -> None:
        """The counts and the notes of one row, for its chosen isotopes."""
        row = self._rows[index]
        result = self._pairs_result
        restricted = restrict_pair(row.pair, result.states, row.isotopes)
        shown = restricted if restricted is not None else row.pair
        table = self._pairs_table
        for column, value in zip((4, 5), total_counts(restricted, result.range_counts) if restricted else (None, None), strict=True):
            item = table.item(index, column)
            item.setText("–" if value is None else format_number(value, grouped=False))
            item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        notes = table.item(index, 6)
        tolerance = float(self._tolerance_spin.value())
        lines = []
        if restricted is None:
            lines.append("No range is left for the chosen isotopes: tick isotopes that both charge states have.")
        lines += overlap_lines(shown, result.states, result.compositions)
        by_tolerance = tolerance_line(shown, result.states, tolerance)
        if by_tolerance:
            lines.append(by_tolerance)
        if not shown.overlaps:
            lines.append(
                "No overlap flagged. This looks at the ranges of the range file only: a peak's tail, "
                "or an ion the range file does not list, is not seen. The spectrum shows the peak."
            )
        known = result.compositions
        notes.setIcon(_notes_icon(has_warning(shown, known), has_hint(shown, known), bool(shown.tolerance_ranges)))
        notes.setText(
            "No range for these isotopes" if restricted is None else notes_text(shown, result.states, known)
        )
        notes.setToolTip("\n".join(lines))
        isotope_tip = "\n".join(
            f"{isotope_label(i, row.pair.element)}: "
            + (f"{n} overlapping ions" if (n := len({o.ion for o in row.pair.overlaps if i in result.states[o.range_index].isotopes})) else "no overlap")
            for i in row.pair.isotopes
        )
        table.cellWidget(index, 3).setToolTip("Overlapping ions on the ranges of each isotope:\n" + isotope_tip)

    def _fit_table_height(self, table: QTableWidget) -> None:
        """Tall enough for its rows (at most about ten), so the page scrolls instead of the table."""
        rows = min(table.rowCount(), 10)
        height = table.horizontalHeader().height() + sum(table.rowHeight(r) for r in range(rows)) + 4
        table.setFixedHeight(max(height, 64))

    def _on_pair_item_changed(self, item: QTableWidgetItem) -> None:
        if self._building or item.column() != 0:
            return
        row = self._rows[item.row()]
        row.ticked = item.checkState() == Qt.CheckState.Checked
        self._remember()
        self._request_field()

    def _on_isotope_toggled(self, _checked: bool) -> None:
        if self._building:
            return
        for index, row in enumerate(self._rows):
            row.isotopes = {iso for iso, box in row.boxes.items() if box.isChecked()}
            self._update_pair_row(index)
        self._remember()
        self._request_field()

    def pair_row(self, index: int) -> dict:
        """What row `index` of the pair table shows (for tests and scripts)."""
        row = self._rows[index]
        table = self._pairs_table
        shown = restrict_pair(row.pair, self._pairs_result.states, row.isotopes) or row.pair
        return {
            "element": row.pair.element,
            "pair": row.pair.csr_label,
            "ticked": row.ticked,
            "isotopes": sorted(row.isotopes),
            "higher": table.item(index, 4).text(),
            "lower": table.item(index, 5).text(),
            "warning": has_warning(shown, self._pairs_result.compositions),
            "hint": has_hint(shown, self._pairs_result.compositions),
            "tolerance": bool(shown.tolerance_ranges),
            "notes_text": table.item(index, 6).text(),
            "notes": table.item(index, 6).toolTip(),
        }

    def set_pair_ticked(self, index: int, ticked: bool) -> None:
        self._pairs_table.item(index, 0).setCheckState(Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)

    def set_pair_isotopes(self, index: int, isotopes) -> None:
        for isotope, box in self._rows[index].boxes.items():
            box.setChecked(isotope in isotopes)

    # --- display ----------------------------------------------------------------------------

    def _make_spectrum_plot(self) -> pg.PlotWidget:
        plot = pg.PlotWidget(
            axisItems={
                "bottom": ZoomAxisItem("bottom"),
                "left": ZoomAxisItem("left"),
            }
        )
        plot.setMinimumSize(QSize(260, 200))
        plot.setMenuEnabled(False)
        plot.hideButtons()
        plot.setLabel("bottom", "m/n (Da)")
        plot.setToolTip(_SPECTRUM_TOOLTIP)
        view_box = plot.getViewBox()
        view_box.setMouseMode(pg.ViewBox.RectMode)
        pan_with_right_drag(view_box)
        view_box.setLimits(yMin=0.0)
        reset_on_double_click(view_box, partial(self._reset_spectrum, plot))
        plot.getAxis("bottom").set_on_reset(partial(self._reset_spectrum, plot, "x"))
        plot.getAxis("left").set_on_reset(partial(self._reset_spectrum, plot, "y"))
        return plot

    def _reset_spectrum(self, plot: pg.PlotWidget, only: str | None = None) -> None:
        """Back to the first view of `plot` (the ranges with some margin), or only its x or y axis."""
        initial = self._spectrum_initial.get(plot)
        if initial is None:
            return
        low, high, top = initial
        view_box = plot.getViewBox()
        if only in (None, "x"):
            view_box.setXRange(low, high, padding=0)
        if only in (None, "y"):
            view_box.setYRange(0.0, top, padding=0)

    def _quantity(self) -> str:
        return self._show_combo.currentData() or QUANTITY_FIELD

    def _arrays(self, r):
        """(value, error over events, bound) of the quantity shown."""
        if self._quantity() == QUANTITY_FIELD:
            return r.field, r.field_err, r.field_upper
        return r.log10_csr, r.log10_csr_err, r.log10_csr_upper

    def _unit(self) -> str:
        return "V/nm" if self._quantity() == QUANTITY_FIELD else ""

    def _quantity_label(self) -> str:
        return "Field (V/nm)" if self._quantity() == QUANTITY_FIELD else "log₁₀ CSR"

    def _current_pair_field(self) -> PairField | None:
        result = self._result
        index = self._pair_combo.currentIndex()
        if result is None or not 0 <= index < len(result.pairs):
            return None
        return result.pairs[index]

    def _render(self, *_args) -> None:
        """Draw the result on display with the display settings; computes nothing."""
        result = self._result
        self._update_pair_combo()
        self._render_table()
        self._render_course()
        self._render_map()
        self._render_spectrum()
        self._render_conflicts()
        if result is None:
            self._set_message(
                "Tick a pair to compute its field." if self._pairs_result is not None else ""
            )
        else:
            self._set_message("")

    def _set_message(self, text: str) -> None:
        self._message_label.setText(text)
        self._message_label.setVisible(bool(text))

    def _update_pair_combo(self) -> None:
        result = self._result
        labels = [] if result is None else [pair_label(p.pair) for p in result.pairs]
        current = [self._pair_combo.itemText(i) for i in range(self._pair_combo.count())]
        if labels == current:
            return
        keep = self._pair_combo.currentText()
        self._pair_combo.blockSignals(True)
        self._pair_combo.clear()
        self._pair_combo.addItems(labels)
        if keep in labels:
            self._pair_combo.setCurrentIndex(labels.index(keep))
        elif labels:
            self._pair_combo.setCurrentIndex(self._best_measured_pair())
        self._pair_combo.blockSignals(False)

    def _best_measured_pair(self) -> int:
        """Index of the pair with the most ions in its smaller peak: the one whose map and spectrum
        say most, shown when nothing has been chosen yet."""
        scores = []
        for pf in self._result.pairs:
            r = pf.overall.result if pf.overall is not None else None
            scores.append(-1.0 if r is None else float(min(r.high[0], r.low[0])))
        return int(np.argmax(scores))

    def _note_text(self) -> str:
        result = self._result
        request = result.request
        parts = {EVENTS_ALL: "All ions", EVENTS_SINGLES: "Singles only", EVENTS_MULTIPLES: "Multiples only"}[request.events]
        if request.exclude_several:
            parts += ", events with several ions of the pair's element excluded"
        if request.background is None:
            parts += " · without background subtraction"
        else:
            width_high, gap_high, width_low, gap_low = request.background

            def sidebands(width: float, gap: float) -> str:
                return f"{'range width' if width <= 0 else f'{width:g} Da'} wide, gap {gap:g} Da"

            parts += (
                " · with background subtraction (sidebands of the higher peak "
                f"{sidebands(width_high, gap_high)}, of the lower peak {sidebands(width_low, gap_low)})"
            )
        depth = result.course_depth
        if depth is not None and depth.direction.assumed:
            parts += " · " + depth.direction.describe()
        return parts

    def _render_table(self) -> None:
        table = self._results_table
        table.setRowCount(0)
        result = self._result
        if result is None:
            self._result_note.setText("")
            return
        self._result_note.setText(self._note_text())
        for pf in result.pairs:
            row = table.rowCount()
            table.insertRow(row)
            overall = pf.overall
            r = overall.result if overall is not None else None
            cells = [pair_label(pf.pair), ", ".join(isotope_label(i, pf.pair.element) for i in pf.pair.isotopes)]
            tips = ["", ""]
            if r is None:
                cells += ["–", "–", "No ion left", "–", "–"]
                tips += ["", "", "The event selection leaves no ion of this pair.", "", ""]
            else:
                cells += [format_number(r.high[0], 0, grouped=False), format_number(r.low[0], 0, grouped=False)]
                tips += ["", ""]
                if r.valid[0]:
                    csr_text = f"{r.csr[0]:.4g} ± {r.csr_err[0]:.2g}"
                    log_text = f"{r.log10_csr[0]:.3f} ± {r.log10_csr_err[0]:.3f}"
                    tips.append(
                        f"Error over events ±{r.csr_err[0]:.3g}; Poisson error (Tegg et al., eq. 19) ±{r.csr_err_poisson[0]:.3g}."
                    )
                    tips.append(
                        f"Error over events ±{r.log10_csr_err[0]:.3g}; Poisson error ±{r.log10_csr_err_poisson[0]:.3g}."
                    )
                    if r.a is None:
                        field_text, field_tip = "no coefficients", "Tegg et al. give no coefficients for this element and pair."
                    elif np.isfinite(r.field[0]):
                        field_text = f"{r.field[0]:.2f} ± {r.field_err[0]:.2f}"
                        field_tip = (
                            f"Error over events ±{r.field_err[0]:.3g} V/nm; Poisson error ±{r.field_err_poisson[0]:.3g} V/nm. "
                            "Statistical only: the model itself is good to about ±15 %."
                        )
                    else:
                        field_text, field_tip = "n/a", f"The ratio lies outside {CSR_MIN:g} … {CSR_MAX:g}, where the fit does not hold."
                    cells += [csr_text, log_text, field_text]
                    tips.append(field_tip)
                elif r.bound[0]:
                    bound_tip = (
                        f"Upper bound at {r.confidence:.0%} confidence: the higher charge state has "
                        f"{r.high[0]:.0f} ions, too few for a value."
                    )
                    cells += [
                        f"< {r.csr_upper[0]:.3g}",
                        f"< {_format_value(r.log10_csr_upper[0], '.2f')}",
                        f"< {_format_value(r.field_upper[0], '.1f')}" if np.isfinite(r.field_upper[0]) else "–",
                    ]
                    tips += [bound_tip, bound_tip, bound_tip]
                else:
                    cells += ["–", "–", "–"]
                    tips += ["Fewer than the minimum number of ions.", "", ""]
            for column, (text, tip) in enumerate(zip(cells, tips, strict=True)):
                item = QTableWidgetItem(text)
                if tip:
                    item.setToolTip(tip)
                if column >= 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row, column, item)
        table.resizeColumnsToContents()
        self._fit_table_height(table)

    def result_rows(self) -> list[list[str]]:
        """The text of the results table, row by row (for tests and scripts)."""
        table = self._results_table
        return [[table.item(r, c).text() for c in range(table.columnCount())] for r in range(table.rowCount())]

    def _pair_color(self, index: int) -> tuple:
        return _PAIR_COLORS[index % len(_PAIR_COLORS)]

    def _render_course(self) -> None:
        plot = self._course_plot
        plot.clear()
        plot.setLabel("left", self._quantity_label())
        result = self._result
        entries = []
        undrawn: list[str] = []
        any_bound = False
        self._course_legend_label.setVisible(False)
        self._course_plot.setToolTip("")
        if result is None:
            return
        if result.course_depth is not None:
            self._course_plot.setToolTip(result.course_depth.direction.describe())
        depths = result.course_depth.mean if result.course_depth is not None else np.array([0.0, 1.0])
        beam = 0.01 * float(np.ptp(depths[np.isfinite(depths)])) if np.isfinite(depths).any() else 0.0
        for k, pf in enumerate(result.pairs):
            fm = pf.course
            if fm is None:
                continue
            r = fm.result
            value, error, bound = self._arrays(r)
            n = value.size
            # Each section at the mean depth of its ions; the sections themselves are of equal
            # numbers of events (a section without a finite z has no depth and is not drawn).
            x = result.course_depth.mean if result.course_depth is not None else (np.arange(n) + 0.5) / n
            color = self._pair_color(k)
            ok = r.valid & np.isfinite(value) & np.isfinite(x)
            limit = r.bound & np.isfinite(bound) & np.isfinite(x)
            if not (ok.any() or limit.any()):
                # No section reaches the minimum number of ions: nothing to draw, so the legend does
                # not name the pair either (it would stand there without a curve).
                undrawn.append(pair_label(pf.pair))
                continue
            curve = plot.plot(x[ok], value[ok], pen=pg.mkPen(color, width=1.2), symbol="o", symbolSize=5, symbolBrush=color, symbolPen=color)
            # The data export (issue #56): the pair as the series; a triangle is an upper bound.
            label = pair_label(pf.pair)
            annotate_export(curve, name=label, columns={"is upper bound": np.zeros(int(ok.sum()), dtype=bool)})
            entries.append((color, label))
            if ok.any():
                plot.addItem(pg.ErrorBarItem(x=x[ok], y=value[ok], height=2 * np.where(np.isfinite(error[ok]), error[ok], 0), beam=beam, pen=pg.mkPen(color)))
            if limit.any():
                any_bound = True
                bounds = pg.ScatterPlotItem(x[limit], bound[limit], symbol="t", size=8, brush=pg.mkBrush(color), pen=pg.mkPen(color))
                annotate_export(bounds, name=label, columns={"is upper bound": np.ones(int(limit.sum()), dtype=bool)})
                plot.addItem(bounds)
        if undrawn:
            tip = self._course_plot.toolTip()
            self._course_plot.setToolTip(
                (tip + "\n" if tip else "")
                + f"Not drawn, no section has enough ions in the two peaks together: {', '.join(undrawn)}."
            )
        parts = [f'<span style="color: rgb({r}, {g}, {b})">&#9632;</span> {html.escape(name)}' for (r, g, b), name in entries]
        if any_bound:
            parts.append("&#9660; upper bound")
        self._course_legend_label.setText("&nbsp;&nbsp; ".join(parts))
        self._course_legend_label.setVisible(bool(parts))

    def course_legend(self) -> list[str]:
        """The names the legend above the course lists (for tests and scripts)."""
        text = self._course_legend_label.text()
        return [] if self._course_legend_label.isHidden() else [
            html.unescape(re.sub("<[^>]+>", "", part)).replace("\u25a0", "").replace("\u25bc", "").strip()
            for part in text.split("&nbsp;&nbsp;")
            if part.strip()
        ]

    # --- the detector map ---

    def _shown_map(self, pf: PairField | None) -> _ShownMap | None:
        """The map of `pf` as drawn: the detector map in the section of the slider, or the map of
        the projection the result was computed for; None without one."""
        if pf is None:
            return None
        if pf.projection is not None:
            pm = pf.projection
            names = pm.projection.axis_names()
            return _ShownMap(pm.result, pm.h_edges, pm.v_edges, 1, 0, "nm", names, pm.projection)
        if pf.detector is None:
            return None
        fm = pf.detector
        section = min(self._section_slider.value(), fm.sequence_bins - 1)
        return _ShownMap(fm.result, fm.x_edges, fm.y_edges, fm.sequence_bins, section, "mm", ("x", "y"), None)

    def _map_arrays(self, shown: _ShownMap):
        """(value, bound mask, bound value, counting mask) of the map's bins in its section, [x, y]."""
        r = shown.result
        value, _, bound_value = self._arrays(r)
        values = shown.grid(value)
        valid = shown.grid(r.valid) & np.isfinite(values)
        bound = shown.grid(r.bound)
        counting = shown.grid(r.valid) | bound
        return np.where(valid, values, np.nan), bound, shown.grid(bound_value), counting

    def _set_map_axis_labels(self, shown: _ShownMap | None) -> None:
        if shown is None or shown.projection is None:
            self._map_plot.setLabel("bottom", "detector x (mm)")
            self._map_plot.setLabel("left", "detector y (mm)")
        else:
            horizontal, vertical = shown.projection.axis_labels()
            self._map_plot.setLabel("bottom", horizontal)
            self._map_plot.setLabel("left", vertical)

    def _clear_map(self) -> None:
        for item in (self._map_image, self._empty_image):
            item.clear()
        self._hatch_item.setData([], [])
        self._outside_item.setData([], [])
        self._hover_item.setData([], [])
        set_map_hint(self._map_hint, None)
        self._section_slider.setEnabled(False)
        self._section_label.setText("")

    def _render_map(self, *_args) -> None:
        pf = self._current_pair_field()
        if pf is not None and pf.detector is not None:
            sections = pf.detector.sequence_bins
            self._section_slider.blockSignals(True)
            self._section_slider.setRange(0, sections - 1)
            if self._section_slider.value() > sections - 1:
                self._section_slider.setValue(sections - 1)
            self._section_slider.blockSignals(False)
        shown = self._shown_map(pf)
        self._set_map_axis_labels(shown)
        if shown is None:
            self._clear_map()
            self._bin_label.setText(
                "No ion is left for the map." if pf is not None else "Hover over a bin for its numbers."
            )
            return
        sections, section = shown.sections, shown.section
        self._section_slider.setEnabled(sections > 1)
        if shown.projection is not None:
            self._section_label.setText(f"Whole measurement, {shown.projection.describe()}")
        else:
            depth = self._section_depth_text(section)
            self._section_label.setText(
                f"Section {section + 1} of {sections} ({100 * section / sections:.0f}–{100 * (section + 1) / sections:.0f} % of the events){depth}"
                if sections > 1
                else f"Whole measurement{depth}"
            )
        values, bound, bound_value, counting = self._map_arrays(shown)
        nx, ny = values.shape
        x0, x1 = float(shown.h_edges[0]), float(shown.h_edges[-1])
        y0, y1 = float(shown.v_edges[0]), float(shown.v_edges[-1])
        rect = QRectF(x0, y0, x1 - x0, y1 - y0)

        diverging = self._colormap_is_diverging()
        quantity = (self._quantity(), pf.pair.element, pf.pair.n_low, diverging)
        center = self._center_value(pf, values)
        # A user-set bound goes with a change of the scale; the center of a sequential scale does
        # not matter.
        moved = diverging and abs(center - self._scale_center) > 1e-9 * max(1.0, abs(center))
        if quantity != self._scale_shown or moved:
            decimals = 2 if self._quantity() == QUANTITY_FIELD else 3
            if diverging:
                self._color_levels.set_scale(SYMMETRIC, center=center, unit=self._unit(), decimals=decimals)
            else:
                self._color_levels.set_scale(LINEAR, unit=self._unit(), decimals=decimals)
            self._scale_shown = quantity
            self._scale_center = center
        self._map_image.setImage(values, autoLevels=False)
        self._map_image.setRect(rect)
        # The data export (issue #56): a hatched bin holds only an upper bound (its value empty).
        upper = np.where(bound & np.isfinite(bound_value), bound_value, np.nan)
        annotate_export(self._map_image, columns={column_name("upper bound", self._unit()): upper})
        # A bin without a single ion is not drawn (the plot's background shows, in the export too); a bin
        # with ions but no value -- too few for one, or only an upper bound -- is a faint gray; a bin
        # with a ratio but no value of the quantity shown (a field outside the range of the field
        # model) a mid gray with a dash (issue #91).
        ions = shown.grid(shown.result.high) + shown.grid(shown.result.low)
        outside = shown.grid(shown.result.valid) & ~np.isfinite(values)
        empty = np.zeros((nx, ny, 4), dtype=np.uint8)
        empty[~np.isfinite(values) & (ions > 0)] = (*theme_color("few_ions_cell")[:3], 255)
        empty[outside] = (*theme_color("outside_model_cell")[:3], 255)
        self._empty_image.setImage(empty, autoLevels=False)
        self._empty_image.setRect(rect)
        finite = values[np.isfinite(values)]
        # A top or side view in which no pixel reaches the minimum count (none with a ratio or a
        # bound) says why, rather than standing there as a gray area. A pixel that reaches it can
        # still lack a field (a ratio outside the model's range): that is not what the hint says.
        nothing = shown.projection is not None and not counting.any()
        set_map_hint(self._map_hint, f"No pixel reaches {MIN_COUNTS} ions.\nTry a larger pixel size." if nothing else None, rect)
        if diverging:
            limit = auto_half_width(finite, center) if finite.size else 1.0
            self._color_levels.set_auto_levels(center - limit, center + limit)
        else:
            self._color_levels.set_auto_levels(*auto_range(finite))
        self._color_bar.setLabel("left", html.escape(self._quantity_label(), quote=False))

        dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
        ix, iy = np.nonzero(bound)
        xs = np.empty(4 * ix.size)
        ys = np.empty(4 * ix.size)
        xs[0::4], xs[1::4], xs[2::4], xs[3::4] = x0 + ix * dx, x0 + (ix + 1) * dx, x0 + ix * dx, x0 + (ix + 1) * dx
        ys[0::4], ys[1::4], ys[2::4], ys[3::4] = y0 + iy * dy, y0 + (iy + 1) * dy, y0 + (iy + 1) * dy, y0 + iy * dy
        self._hatch_item.setData(xs, ys)
        ix, iy = np.nonzero(outside)
        xs = np.empty(2 * ix.size)
        xs[0::2], xs[1::2] = x0 + (ix + 0.2) * dx, x0 + (ix + 0.8) * dx
        ys = np.repeat(y0 + (iy + 0.5) * dy, 2)
        self._outside_item.setData(xs, ys)
        self._outside_item.setPen(pg.mkPen(theme_color("outside_model_mark"), width=2))
        self._map_plot.getViewBox().setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0.03)
        self._update_hover_marker()

    def _colormap_is_diverging(self) -> bool:
        return self._colormap_combo.currentText() in DIVERGING_COLORMAPS

    def _on_colormap_chosen(self, _index: int) -> None:
        self._colormap_chosen = True

    def _on_colormap_changed(self, *_args) -> None:
        """Recolor the map from the chosen scale: no recomputation, the result stays as it is."""
        name = self._colormap_combo.currentText()
        if not name:
            return
        self._color_bar.setColorMap(pg.colormap.get(name, source="matplotlib"))
        if self._result is not None:
            self._render_map()

    def _section_depth_text(self, section: int) -> str:
        """", depth 12.3–18.9 nm" for map section `section` (empty if it has no depth): between the
        0.1 % and 99.9 % quantiles of its ions' depths, so a few stray ions do not stretch it (every
        ion still belongs to its section)."""
        depths = self._result.map_depth if self._result is not None else None
        if depths is None or not (0 <= section < depths.q_low.size) or not np.isfinite(depths.q_low[section]):
            return ""
        return f", depth {depths.q_low[section]:.1f}–{depths.q_high[section]:.1f} nm"

    def _center_value(self, pf: PairField, values: np.ndarray) -> float:
        """The color scale's center: the quantity of the whole measurement (else the median of the bins)."""
        if pf.overall is not None:
            overall = self._arrays(pf.overall.result)[0][0]
            if np.isfinite(overall):
                return float(overall)
        finite = values[np.isfinite(values)]
        return float(np.median(finite)) if finite.size else 0.0

    def bin_at(self, x: float, y: float) -> tuple[int, int] | None:
        """The (horizontal, vertical) index of the map bin at the plot position (x, y) -- detector mm
        or projection nm --, or None outside the map."""
        shown = self._shown_map(self._current_pair_field())
        if shown is None:
            return None
        h_edges, v_edges = shown.h_edges, shown.v_edges
        if not (h_edges[0] <= x <= h_edges[-1] and v_edges[0] <= y <= v_edges[-1]):
            return None
        ix = min(int(np.searchsorted(h_edges, x, side="right")) - 1, shown.shape[0] - 1)
        iy = min(int(np.searchsorted(v_edges, y, side="right")) - 1, shown.shape[1] - 1)
        return ix, iy

    def bin_text(self, ix: int, iy: int) -> str:
        """The numbers of map bin (ix, iy) in the section shown: value and errors, or the bound, or
        why the bin is empty."""
        shown = self._shown_map(self._current_pair_field())
        if shown is None:
            return ""
        flat = shown.flat(ix, iy)
        r = shown.result
        (h_name, v_name), unit, h, v = shown.names, shown.unit, shown.h_edges, shown.v_edges
        head = (
            f"{h_name} {h[ix]:g}…{h[ix + 1]:g} {unit}, {v_name} {v[iy]:g}…{v[iy + 1]:g} {unit}: "
            f"{r.high[flat]:.0f} ions in the higher peak, {r.low[flat]:.0f} in the lower."
        )
        if r.valid[flat] and not np.isfinite(r.field[flat]):
            ratio = (
                f"CSR {r.csr[flat]:.4g} ± {r.csr_err[flat]:.2g}; log₁₀ CSR {r.log10_csr[flat]:.3f} ± "
                f"{r.log10_csr_err[flat]:.3f} (errors over events)."
            )
            if r.a is None:
                why = "No field: the field model has no coefficients for this element and pair of charge states"
            else:
                why = (
                    f"Outside the field model: the ratio lies outside {CSR_MIN:g} … {CSR_MAX:g}, where the "
                    "approximation of the post-ionization curves holds, so it gives no field"
                )
            return f"{head}\n{ratio}\n{why} (drawn in mid gray with a dash)."
        if r.valid[flat]:
            return (
                f"{head}\nField {r.field[flat]:.2f} ± {r.field_err[flat]:.2f} V/nm; CSR {r.csr[flat]:.4g} ± {r.csr_err[flat]:.2g}; "
                f"log₁₀ CSR {r.log10_csr[flat]:.3f} ± {r.log10_csr_err[flat]:.3f} (errors over events)."
            )
        if r.bound[flat]:
            field = f"field < {r.field_upper[flat]:.1f} V/nm, " if np.isfinite(r.field_upper[flat]) else ""
            return (
                f"{head}\nUpper bound ({r.confidence:.0%}): {field}CSR < {r.csr_upper[flat]:.3g}, "
                f"log₁₀ CSR < {_format_value(r.log10_csr_upper[flat], '.2f')}. The higher charge state has too few ions for a value."
            )
        if r.high[flat] + r.low[flat] == 0:
            return f"{head}\nEmpty: no ion in this bin (drawn in the background color)."
        return f"{head}\nToo few ions: fewer than {r.min_counts:.0f} in both peaks together (drawn in light gray)."

    def _on_map_mouse_moved(self, scene_pos) -> None:
        if not self._map_plot.getViewBox().sceneBoundingRect().contains(scene_pos):
            self._set_hover(None)
            return
        point = self._map_plot.getViewBox().mapSceneToView(scene_pos)
        self._set_hover(self.bin_at(point.x(), point.y()))

    def _set_hover(self, cell: tuple[int, int] | None) -> None:
        if cell == self._hover_bin:
            return
        self._hover_bin = cell
        self._update_hover_marker()
        if cell is None:
            self._bin_label.setText("Hover over a bin for its numbers.")
            QToolTip.hideText()
            return
        text = self.bin_text(*cell)
        self._bin_label.setText(text)
        show_tooltip(QCursor.pos(), text, self._map_plot)

    def _update_hover_marker(self) -> None:
        shown = self._shown_map(self._current_pair_field())
        cell = self._hover_bin
        if cell is None or shown is None:
            self._hover_item.setData([], [])
            return
        ix, iy = cell
        if ix >= shown.shape[0] or iy >= shown.shape[1]:
            self._hover_item.setData([], [])
            return
        x0, x1, y0, y1 = shown.h_edges[ix], shown.h_edges[ix + 1], shown.v_edges[iy], shown.v_edges[iy + 1]
        self._hover_item.setData([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0])
        self._hover_item.setPen(pg.mkPen(theme_color("foreground"), width=2))

    def eventFilter(self, watched, event) -> bool:
        from PySide6.QtCore import QEvent

        if watched is self._map_plot.viewport() and event.type() == QEvent.Type.Leave:
            self._set_hover(None)
        return super().eventFilter(watched, event)

    # --- the spectrum and the sideband check ---

    def _render_spectrum(self) -> None:
        pf = self._current_pair_field()
        for plot in (self._spectrum_high, self._spectrum_low):
            plot.clear()
        if pf is None:
            self._spectrum_window_shown.clear()
            return
        for plot, window, side in ((self._spectrum_high, pf.spectrum_high, "higher"), (self._spectrum_low, pf.spectrum_low, "lower")):
            plot.setTitle(f"{pair_label(pf.pair)}: {side} charge state, all ions", size="9pt")
            for lo, hi in window.sidebands:
                region = pg.LinearRegionItem(values=(lo, hi), movable=False, brush=pg.mkBrush(240, 150, 30, 70), pen=pg.mkPen(240, 150, 30, 160))
                region.setZValue(-20)
                plot.addItem(region)
            for lo, hi in window.ranges:
                region = pg.LinearRegionItem(values=(lo, hi), movable=False, brush=pg.mkBrush(60, 130, 210, 70), pen=pg.mkPen(60, 130, 210, 160))
                region.setZValue(-10)
                plot.addItem(region)
            curve = pg.PlotDataItem(window.edges, window.counts, stepMode="center", pen=pg.mkPen(theme_color("neutral_curve"), width=1))
            plot.addItem(curve)
            # A window not drawn before (another pair, a new result) starts at its first view; the
            # same window drawn again (the quantity changed) keeps the user's zoom.
            if self._spectrum_window_shown.get(plot) is not window:
                self._spectrum_window_shown[plot] = window
                low, high = window.view
                inside = window.counts[(window.edges[1:] > low) & (window.edges[:-1] < high)]
                top = max(float(inside.max()) if inside.size else 0.0, 1.0) * 1.08
                self._spectrum_initial[plot] = (low, high, top)
                self._reset_spectrum(plot)

    def _render_conflicts(self) -> None:
        label = self._conflicts_label
        result = self._result
        if result is None or result.request.background is None:
            label.setVisible(False)
            return
        conflicts = [(pair_label(pf.pair), c) for pf in result.pairs for c in pf.conflicts]
        text = "rgb({}, {}, {})".format(*theme_color("hint_text")[:3])
        if not conflicts:
            label.setStyleSheet("")
            self._conflicts_background.set_colors(None)
            label.setText(
                "Sideband check: no other range of the range file and no ion it lists lies in the sidebands. "
                "A peak's own tail is not checked: look at the spectrum."
            )
            label.setVisible(True)
            return
        lines = []
        for name, c in conflicts[:12]:
            what = f"range {html.escape(c.what)}" if c.kind == "range" else f"{html.escape(c.what)} (abundance {c.abundance:.3g})"
            lines.append(f"{html.escape(name)}: the {c.side} sideband {c.window[0]:.3f}–{c.window[1]:.3f} Da may hold {what}")
        if len(conflicts) > 12:
            lines.append(f"… and {len(conflicts) - 12} more")
        label.setStyleSheet(f"QLabel {{ color: {text}; padding: {PADDING}px; }}")
        self._conflicts_background.set_colors(QColor(*theme_color("hint_background")[:3]))
        label.setText("<b>Sideband check: something other than background may lie in the sidebands</b><br>" + "<br>".join(lines))
        label.setVisible(True)

    def conflicts_text(self) -> str:
        """The text of the sideband check, empty while it is hidden (for tests and scripts)."""
        return self._conflicts_label.text() if not self._conflicts_label.isHidden() else ""

    def map_hint(self) -> str:
        """The hint on the map, empty while none is shown (for tests and scripts)."""
        return map_hint_text(self._map_hint)

    def _apply_theme(self, *_args) -> None:
        for plot in (self._course_plot, self._map_plot, self._spectrum_high, self._spectrum_low):
            restyle_view(plot)
        accent = theme_color("accent")
        for plot in (self._spectrum_high, self._spectrum_low):
            set_rubber_band_color(plot.getViewBox(), accent)
            plot.getAxis("bottom").set_color(accent)
            plot.getAxis("left").set_color(accent)
        restyle_axes(self._color_bar)
        if not self._colormap_chosen:
            # Follows the theme until the user picks a scale (`_on_colormap_changed` recolors).
            self._colormap_combo.setCurrentText(default_diverging_colormap())
        self._color_bar.setColorMap(pg.colormap.get(self._colormap_combo.currentText(), source="matplotlib"))
        if self._result is not None:
            self._render()
