"""Mass spectrum view: bin width and linear/log toggle, ranges colored into the peaks.

Runs `lime_apt.analysis.spectrum.mass_spectrum` on a `QThread` (see
"Code conventions" in CONTRIBUTING.md); this module only calls that function and
displays its result with pyqtgraph, no analysis logic of its own.

Panning/zooming is limited (`ViewBox.setLimits`) to non-negative mass and
non-negative counts — see the comment where that's set up for why the same
numeric floor works in both the linear and the logarithmic y-axis mode.

Beyond the ViewBox's own rectangle zoom, each axis can be zoomed on its
own by dragging below (x) or beside (y) the plot — `ZoomAxisItem`
(`_plot_common.py`) replaces the plain axis items with ones that turn that
drag into a single-axis `setXRange`/`setYRange` instead of pyqtgraph's
default (silently panning just that axis, with no visual feedback);
double-clicking an axis resets that axis alone.

The range table and the colored overlays are built from
`dataset.effective_ranges`, not `dataset.ranges` — a species deselected in
`species_selector_view.SpeciesSelectorView` disappears from both, exactly
as if its ranges were removed from the file (`refresh_species_selection`,
called by `main_window.py` when the selection changes). The mass spectrum
curve itself is unaffected: it is always every ion's mass, ranged or not.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lime_apt.analysis.spectrum import MassSpectrum, mass_spectrum
from lime_apt.app._busy import BusyThread
from lime_apt.app._compute_when_shown import HoldComputationsMixin
from lime_apt.app._error_common import ErrorBanner
from lime_apt.app._explanation_common import CollapsibleExplanation
from lime_apt.app._layout_metrics import page_layout, panel_splitter
from lime_apt.app._number_fields import DoubleSpinBox
from lime_apt.app._plot_common import (
    DecadeLabelZoomAxisItem,
    ZoomAxisItem,
    on_theme_changed,
    pan_with_right_drag,
    reset_on_double_click,
    restyle_view,
    set_rubber_band_color,
    species_color,
    theme_color,
)
from lime_apt.app._plot_data import annotate_export
from lime_apt.app._plot_export import control_parameters, register_plot
from lime_apt.app._shown_result import result_cleared, result_shown
from lime_apt.app._table_copy import install_table_copy
from lime_apt.app._view_settings import ViewSettings
from lime_apt.core.ion_names import species_name as display_species_name

DEFAULT_BIN_WIDTH = 0.1
# The x-axis (issue #123): the mass-to-charge ratio (Da), or the raw time of flight of the .epos file
# (`EPOS_DTYPE`: ns). The bin width of the time of flight: about the width of a peak at 0.5 ns.
AXIS_MN = "mn"
AXIS_TOF = "tof"
DEFAULT_TOF_BIN_WIDTH = 0.5


class MassSpectrumWorker(BusyThread):
    """Computes a `MassSpectrum` off the GUI thread; range is the data's own min/max."""

    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(self, m_n: np.ndarray, bin_width: float, parent=None) -> None:
        super().__init__(parent)
        self._m_n = m_n
        self._bin_width = bin_width

    def run(self) -> None:
        try:
            lo = float(np.min(self._m_n))
            hi = float(np.max(self._m_n))
            if hi <= lo:
                hi = lo + self._bin_width
            result = mass_spectrum(self._m_n, self._bin_width, (lo, hi))
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        self.finished_result.emit(result)


class MassSpectrumView(HoldComputationsMixin, QWidget):
    """Mass spectrum plot for one dataset.

    Bin width control, log/linear toggle, ranges filled into the peaks,
    rectangle zoom, and a range list beside the plot (clicking a row zooms
    to that range).
    """

    EXPORT_VIEW_TITLE = "Mass spectrum"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._dataset = None
        self._worker: MassSpectrumWorker | None = None
        self._range_curves: list[pg.PlotDataItem] = []
        self._last_edges: np.ndarray | None = None
        self._last_counts: np.ndarray | None = None

        self._bin_width_spin = DoubleSpinBox()
        self._bin_width_spin.setDecimals(3)
        self._bin_width_spin.setRange(0.001, 50.0)
        self._bin_width_spin.setSingleStep(0.01)
        self._bin_width_spin.setValue(DEFAULT_BIN_WIDTH)
        self._bin_width_spin.setSuffix(" Da")
        self._bin_width_spin.setKeyboardTracking(False)
        self._bin_width_spin.valueChanged.connect(self._recompute)

        self._tof_bin_width_spin = DoubleSpinBox()
        self._tof_bin_width_spin.setDecimals(3)
        self._tof_bin_width_spin.setRange(0.001, 1000.0)
        self._tof_bin_width_spin.setSingleStep(0.1)
        self._tof_bin_width_spin.setValue(DEFAULT_TOF_BIN_WIDTH)
        self._tof_bin_width_spin.setSuffix(" ns")
        self._tof_bin_width_spin.setKeyboardTracking(False)
        self._tof_bin_width_spin.setToolTip("Width of a bin of the time of flight, in ns.")
        self._tof_bin_width_spin.valueChanged.connect(self._recompute)
        self._bin_width_spin.setToolTip("Width of a bin of the mass-to-charge ratio, in Da.")

        self._x_axis_combo = QComboBox()
        self._x_axis_combo.addItem("m/n (Da)", userData=AXIS_MN)
        self._x_axis_combo.addItem("ToF (ns)", userData=AXIS_TOF)
        self._x_axis_combo.setToolTip(
            "What the x-axis shows: the mass-to-charge ratio m/n in Da, or the raw time of flight of the "
            "ions in ns, as recorded in the .epos file (before any conversion to mass). Ranges and the "
            "range table are ranges of m/n and are left out of the time-of-flight view; each axis has "
            "its own bin width."
        )
        self._x_axis_combo.currentIndexChanged.connect(self._on_x_axis_changed)
        self._result_axis = AXIS_MN  # the axis of the computation that is running or showing

        self._log_checkbox = QCheckBox("Logarithmic y-axis")
        self._log_checkbox.toggled.connect(self._on_log_toggled)

        self._reset_zoom_button = QPushButton("Reset zoom")
        self._reset_zoom_button.setToolTip("Or double-click the plot.")
        self._reset_zoom_button.clicked.connect(self._reset_zoom)

        self._error_banner = ErrorBanner()

        self._explanation_label = CollapsibleExplanation(
            "Number of ions per bin of the mass-to-charge ratio, or of the time of flight.",
            "Every ion of the dataset is counted, whatever the multiplicity of its event and "
            "whether or not it lies in a range; the bins run from the smallest to the largest "
            "mass-to-charge ratio in the file, in steps of \"Bin width\". The colored areas are "
            "the ranges of the range file as read, nothing is fitted or subtracted: no "
            "background, no deconvolution of overlapping peaks. A bin is colored as a whole "
            "as soon as it overlaps a range, so with wide bins the colored area reaches beyond "
            "the range by up to one bin on either side; the range table has the exact ends. "
            "For the species of an ion, a range contains its lower end but not its upper end: "
            "a mass on the boundary two touching ranges share belongs to the upper one. "
            "Species deselected in the species list disappear from the colored areas and the "
            "range table; the curve itself stays the same.\n\n"
            "\"x-axis: ToF (ns)\" shows the same ions over the raw time of flight of the .epos file, in "
            "ns, in bins of its own \"Bin width\" (the bins again run from the smallest to the largest "
            "time of flight in the file). The ranges are ranges of m/n, the mass-to-charge ratio: in the "
            "time-of-flight view the colored areas and the range table are left out, and the "
            "spectrum is the uncolored curve of all ions. The time of flight is the raw value of the "
            "file: not corrected for the voltage or the flight path, which the mass-to-charge "
            "ratio is. The peaks are therefore wider than in the m/n spectrum, because the voltage "
            "changes during the measurement and the same mass arrives at a different time of "
            "flight depending on when it evaporated; peaks of equal width in Da are not of equal "
            "width in ns either."
        )
        self._explanation_label.set_code_reference("Mass spectrum")

        # Remembered across sessions (`_view_settings`); the zoom is not.
        self._view_settings = ViewSettings(self)
        self._view_settings.add_control("x_axis", self._x_axis_combo)
        self._view_settings.add_control("bin_width", self._bin_width_spin)
        self._view_settings.add_control("bin_width_tof", self._tof_bin_width_spin)
        self._view_settings.add_control("log_y", self._log_checkbox)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("x-axis:"))
        controls.addWidget(self._x_axis_combo)
        controls.addWidget(QLabel("Bin width:"))
        controls.addWidget(self._bin_width_spin)
        controls.addWidget(self._tof_bin_width_spin)
        self._tof_bin_width_spin.setVisible(False)  # the m/n axis is the default
        controls.addWidget(self._log_checkbox)
        controls.addWidget(self._reset_zoom_button)
        controls.addWidget(self._view_settings.reset_button())
        controls.addStretch()

        # bottom/left get ZoomAxisItem instead of the plain default AxisItem
        # so dragging below/beside the plot zooms that one axis alone (see
        # _plot_common.py) — right/top stay plain AxisItems (hidden by
        # default on a PlotWidget, so this only matters if they're ever
        # shown).
        self._plot = pg.PlotWidget(axisItems={"bottom": ZoomAxisItem("bottom"), "left": DecadeLabelZoomAxisItem("left")})
        self._set_axis_label(AXIS_MN)
        self._plot.setLabel("left", "count (ions)")
        self._plot.getAxis("bottom").enableAutoSIPrefix(False)
        self._plot.getAxis("left").enableAutoSIPrefix(False)
        view_box = self._plot.getViewBox()
        view_box.setMouseMode(pg.ViewBox.RectMode)
        pan_with_right_drag(view_box)
        # Neither axis has a physical negative side: m/n can't be negative,
        # and neither can a count. In log mode pyqtgraph transforms curve
        # data to log10 before it ever reaches the ViewBox, so the y
        # coordinate there *is* log10(counts) — its floor is log10(1) = 0,
        # the smallest count a bin can actually have (log10(0) is
        # undefined), which happens to be the same literal value as the
        # linear-mode floor of 0 counts, for an unrelated reason. One fixed
        # limit therefore covers both modes; it doesn't need to change
        # when `_on_log_toggled` fires.
        view_box.setLimits(xMin=0.0, yMin=0.0)
        reset_on_double_click(view_box, self._reset_zoom)
        self._curve = self._plot.plot(
            [0.0, 1.0],
            [0.0],
            stepMode="center",
            fillLevel=0,
            antialias=False,
        )
        annotate_export(self._curve, name="all ions")  # the data export (issue #56)

        self._range_table = QTableWidget()
        install_table_copy(self._range_table)  # Ctrl+C / Copy: the selected cells as text (issue #118)
        self._range_table.setColumnCount(5)
        self._range_table.setHorizontalHeaderLabels(["", "Species", "Lower [Da]", "Upper [Da]", "Atoms"])
        self._range_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._range_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._range_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._range_table.verticalHeader().setVisible(False)
        self._range_table.cellClicked.connect(self._on_range_row_clicked)

        self._no_ranges_label = QLabel("No range file loaded.")
        self._no_ranges_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        range_panel = QWidget()
        range_panel_layout = QVBoxLayout(range_panel)
        range_panel_layout.setContentsMargins(0, 0, 0, 0)
        self._range_hint_label = QLabel("The ranges are ranges of m/n: not shown over the time of flight.")
        self._range_hint_label.setWordWrap(True)
        self._range_hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._range_hint_label.setVisible(False)
        range_panel_layout.addWidget(self._range_hint_label)
        range_panel_layout.addWidget(self._no_ranges_label)
        range_panel_layout.addWidget(self._range_table)

        self._splitter = panel_splitter(QSplitter(Qt.Orientation.Horizontal))
        self._splitter.addWidget(self._plot)
        self._splitter.addWidget(range_panel)
        self._splitter.setStretchFactor(0, 1)
        # 0, not another positive weight: with two positive stretch factors,
        # QSplitter.setSizes distributes space by *ratio* of the requested
        # sizes, so a large placeholder like _size_range_panel_to_content's
        # "give the other pane everything else" trick doesn't leave this
        # pane its literal requested width — confirmed in isolation (a bare
        # two-pane splitter with stretch (3, 1) collapsed a small requested
        # size to 0 next to a large placeholder on the other pane). Stretch
        # 0 is a hard Qt special case: that pane's own requested/current
        # size is left untouched by resize-driven redistribution, and only
        # the positive-stretch pane(s) absorb extra or missing space — the
        # same mechanism `main_window.py` uses to keep the dataset list a
        # fixed sidebar width. The range panel no longer grows with the
        # window, but stays fully draggable by hand either way.
        self._splitter.setStretchFactor(1, 0)

        layout = page_layout(self)
        layout.addLayout(controls)
        layout.addWidget(self._error_banner)
        layout.addWidget(self._explanation_label)
        layout.addWidget(self._splitter)

        on_theme_changed(self._apply_theme)
        self._apply_theme()
        register_plot(self, self._plot, "Mass spectrum")
        self._view_settings.restore()

    def plot_parameters(self) -> dict:
        """The settings that determine the plot (issue #27, `_plot_export`)."""
        tof = self._axis() == AXIS_TOF
        parameters = {"x-axis": "time of flight (ns)" if tof else "m/n (Da)"}
        parameters.update(control_parameters([
            ("Bin width", self._tof_bin_width_spin if tof else self._bin_width_spin),
            ("Logarithmic y-axis", self._log_checkbox),
        ]))  # fmt: skip
        parameters["ions"] = "all ions, whatever their multiplicity and whether ranged"
        parameters["colored areas"] = (
            "none: the ranges are ranges of m/n and are left out of the time-of-flight view"
            if tof
            else "the ranges of the range file (selected species), nothing fitted or subtracted"
        )
        return parameters

    def _axis(self) -> str:
        return self._x_axis_combo.currentData() or AXIS_MN

    def _on_x_axis_changed(self, _index: int) -> None:
        tof = self._axis() == AXIS_TOF
        self._bin_width_spin.setVisible(not tof)
        self._tof_bin_width_spin.setVisible(tof)
        self._set_axis_label(self._axis())
        if tof:  # the ranges are ranges of m/n
            self._clear_range_overlays()
        self._range_table.setVisible(not tof and self._dataset is not None and self._dataset.ranges is not None)
        self._range_hint_label.setVisible(tof)
        self._recompute()

    def _set_axis_label(self, axis: str) -> None:
        if axis == AXIS_TOF:
            self._plot.setLabel("bottom", "time of flight", units="ns")
        else:
            self._plot.setLabel("bottom", "m/n", units="Da")

    def _clear_range_overlays(self) -> None:
        for curve in self._range_curves:
            self._plot.removeItem(curve)
        self._range_curves.clear()

    def _apply_theme(self, *_args) -> None:
        restyle_view(self._plot)
        accent = theme_color("accent")
        set_rubber_band_color(self._plot.getViewBox(), accent)
        self._plot.getAxis("bottom").set_color(accent)
        self._plot.getAxis("left").set_color(accent)
        curve_color = theme_color("neutral_curve")
        self._curve.setPen(pg.mkPen(curve_color, width=1))
        self._curve.setBrush((*curve_color, 120))
        if self._dataset is not None:
            self._populate_range_table(self._dataset.effective_ranges)
        if self._last_edges is not None and self._last_counts is not None and self._result_axis == AXIS_MN:
            self._update_range_overlays(self._last_edges, self._last_counts)

    def set_dataset(self, dataset) -> None:
        self._dataset = dataset
        self._clear_result()
        self._populate_range_table(dataset.effective_ranges)
        if dataset.ranges is not None:
            self._size_range_panel_to_content()
        self._recompute()

    def _clear_result(self) -> None:
        """Remove the spectrum on display, with its range areas: nothing of another dataset, and
        nothing older under the banner of a failed computation (issue #137, `_shown_result`). The
        range table is the dataset's range file, not a result: it stays."""
        result_cleared(self)
        self._last_edges = None
        self._last_counts = None
        self._curve.clear()
        self._clear_range_overlays()

    def refresh_species_selection(self) -> None:
        """Re-read `self._dataset.effective_ranges` after a species was (de)selected elsewhere.

        Only the range table and the colored range overlays depend on
        species selection — the spectrum curve itself doesn't — so this
        re-populates just those, without touching the bin width, the
        splitter width the user may have dragged, or the current zoom
        (unlike `set_dataset`, which is for a genuinely new dataset).
        """
        if self._dataset is None:
            return
        self._populate_range_table(self._dataset.effective_ranges)
        if self._last_edges is not None and self._last_counts is not None and self._result_axis == AXIS_MN:
            self._update_range_overlays(self._last_edges, self._last_counts)

    def _on_log_toggled(self, checked: bool) -> None:
        self._plot.setLogMode(y=checked)

    def _reset_zoom(self) -> None:
        self._plot.getViewBox().autoRange()

    def _populate_range_table(self, ranges) -> None:
        if ranges is None:
            self._range_table.setRowCount(0)
            self._no_ranges_label.setVisible(True)
            self._range_table.setVisible(False)
            return

        self._no_ranges_label.setVisible(False)
        self._range_table.setVisible(self._axis() != AXIS_TOF)

        # RrngData keeps range_lower/range_upper sorted ascending already (see io/rrng.py).
        n = ranges.range_lower.size
        self._range_table.setRowCount(n)
        for row in range(n):
            species = ranges.range_species[row]
            color_hex = ranges.species_colors[species]
            color = species_color(color_hex)

            color_item = QTableWidgetItem()
            color_item.setBackground(color)
            self._range_table.setItem(row, 0, color_item)
            self._range_table.setItem(row, 1, QTableWidgetItem(display_species_name(ranges.species_names[species])))
            self._range_table.setItem(row, 2, QTableWidgetItem(f"{ranges.range_lower[row]:.4f}"))
            self._range_table.setItem(row, 3, QTableWidgetItem(f"{ranges.range_upper[row]:.4f}"))
            self._range_table.setItem(row, 4, QTableWidgetItem(str(int(ranges.n_atoms[species]))))
        self._range_table.resizeColumnsToContents()

    def _size_range_panel_to_content(self) -> None:
        """Widen the range panel so every column is visible without horizontal scrolling, on open.

        Called once, right after `set_dataset` first populates the range
        table for a newly loaded dataset — not from `_apply_theme`, which
        re-populates the same table on every theme switch but must not
        override a width the user has since dragged to something else.
        `resizeColumnsToContents()` (already run by `_populate_range_table`
        just before this) has fixed each column's width by now; this sums
        them up and adds what `columnWidth` doesn't account for — the
        table's own frame and its vertical scrollbar — then gives the
        splitter's other pane (the plot) everything else, the same
        "second value far past any real size" idiom `main_window.py` uses
        for the same purpose.
        """
        table = self._range_table
        content_width = sum(table.columnWidth(i) for i in range(table.columnCount()))
        frame = 2 * table.frameWidth()
        scrollbar = table.verticalScrollBar().sizeHint().width()
        panel_width = content_width + frame + scrollbar
        self._splitter.setSizes([1_000_000, panel_width])

    def _on_range_row_clicked(self, row: int, _column: int) -> None:
        ranges = self._dataset.effective_ranges if self._dataset is not None else None
        if ranges is None or not (0 <= row < ranges.range_lower.size):
            return
        lower = float(ranges.range_lower[row])
        upper = float(ranges.range_upper[row])
        margin = max((upper - lower) * 0.1, 0.05)
        self._plot.setXRange(lower - margin, upper + margin, padding=0)

    def _on_worker_finished(self) -> None:
        # A bound method, not a lambda capturing `self`: the worker is the view's child, so a
        # lambda held by its signal would keep the view alive through Qt (see "Code conventions" in CONTRIBUTING.md).
        self._bin_width_spin.setEnabled(True)
        self._tof_bin_width_spin.setEnabled(True)
        self._x_axis_combo.setEnabled(True)

    def _recompute(self) -> None:
        if self._dataset is None or self._held("_recompute"):
            return
        if self._worker is not None and self._worker.isRunning():
            return

        self._error_banner.clear()
        self._bin_width_spin.setEnabled(False)
        self._tof_bin_width_spin.setEnabled(False)
        self._x_axis_combo.setEnabled(False)
        self._result_axis = self._axis()
        if self._result_axis == AXIS_TOF:
            values, bin_width = self._dataset.epos.tof, self._tof_bin_width_spin.value()
        else:
            values, bin_width = self._dataset.epos.m_n, self._bin_width_spin.value()
        self._worker = MassSpectrumWorker(values, bin_width, self)
        self._worker.finished_result.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.start()

    def _on_result(self, result: MassSpectrum) -> None:
        result_shown(self)
        self._last_edges = result.edges
        self._last_counts = result.counts
        self._curve.setData(result.edges, result.counts, stepMode="center")
        self._plot.setXRange(result.edges[0], result.edges[-1], padding=0)
        self._set_axis_label(self._result_axis)
        if self._result_axis == AXIS_MN:
            self._update_range_overlays(result.edges, result.counts)
        else:
            self._clear_range_overlays()

    def _on_failed(self, message: str) -> None:
        self._clear_result()
        self._error_banner.show_error("Failed to compute mass spectrum", message)

    def _update_range_overlays(self, edges: np.ndarray, counts: np.ndarray) -> None:
        """Redraw each range as its own filled step curve, cropped to that range's own bins.

        Each curve is sliced to the bins the range actually overlaps, plus one
        bin of padding on each side forced to 0 so the fill still drops
        cleanly to the same baseline the main curve sits on — instead of
        plotting the full edges/counts array (masked to 0 outside the range)
        for every single range. With many narrow ranges over a finely binned
        spectrum, that full-array approach drew orders of magnitude more
        points than necessary; a range only ever needs its own few bins.
        """
        for curve in self._range_curves:
            self._plot.removeItem(curve)
        self._range_curves.clear()

        ranges = self._dataset.effective_ranges if self._dataset is not None else None
        if ranges is None:
            return

        lo, hi = edges[0], edges[-1]
        bin_lower = edges[:-1]
        bin_upper = edges[1:]
        n_bins = counts.size
        for lower, upper, species in zip(ranges.range_lower, ranges.range_upper, ranges.range_species):
            if upper <= lo or lower >= hi:
                continue
            in_range = np.flatnonzero((bin_upper > lower) & (bin_lower < upper))
            if in_range.size == 0:
                continue

            start = max(in_range[0] - 1, 0)
            end = min(in_range[-1] + 1, n_bins - 1)
            sliced_counts = counts[start : end + 1].copy()
            if start < in_range[0]:
                sliced_counts[0] = 0
            if end > in_range[-1]:
                sliced_counts[-1] = 0
            sliced_edges = edges[start : end + 2]

            color_hex = ranges.species_colors[species]
            color = species_color(color_hex)
            color.setAlpha(200)

            curve = self._plot.plot(
                sliced_edges,
                sliced_counts,
                stepMode="center",
                fillLevel=0,
                brush=color,
                pen=None,
                antialias=False,
            )
            # The data export (issue #56): the colored area is the counts of a range's bins.
            annotate_export(curve, name=f"range {ranges.species_names[species]}")
            curve.setZValue(1)
            self._range_curves.append(curve)
