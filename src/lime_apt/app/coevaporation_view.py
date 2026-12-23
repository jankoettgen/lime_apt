"""Co-evaporation view: observed vs. multinomial-expected species combinations for one multiplicity.

Runs `lime_apt.io.rrng.assign_species` and
`lime_apt.analysis.coevaporation.coevaporation_analysis` on a `QThread`
(see "Code conventions" in CONTRIBUTING.md); this module only calls those
functions and displays their result, no analysis logic of its own.

Species assignment needs a range file to work from, same as
`composition_view`: without one there is nothing to compute here. If
`dataset.ranges` is `None`, `set_dataset` shows only an explanatory hint
and no controls or table — it does not start a worker.

The table shows, per species combination of the selected multiplicity:
observed count, multinomial-expected count, the standardized residual (a
z-like standardized measure of how *certain* the deviation is — see
`CoevaporationAnalysis.residual`), and the enrichment ratio
observed/expected (how *large* the deviation is). These two answer
different questions and are shown side by side deliberately, the same
distinction docs/user_guide.md#saxey-significance draws for the Saxey significance
map — a combination can be highly significant (large |residual|,
because it has many events) yet only mildly enriched, or the reverse for a
rare combination. The table is sorted by descending |residual|, not by
enrichment, so the most statistically conspicuous combinations — the ones
docs/user_guide.md#coevaporation-reading discusses — sort to the top.

`chi2 / df` for the selected multiplicity is shown as a per-multiplicity
goodness-of-fit summary (the classic "reduced chi-square": close to 1
means the multinomial null describes this multiplicity's data well,
much larger means it doesn't, already accounting via `df` for the
per-species proportions estimated from the same data — see
`CoevaporationAnalysis`). This is a different summary than the analysis
module's own `chi2_per_event`: that one is chosen there specifically for
comparing effect size *across* multiplicities with different event
counts (see its docstring), which this single-multiplicity view has no
need for.

Next to the table, a species-by-species matrix (`_update_matrix`) shows the
same per-combination values as an image: color by residual or enrichment
(`_matrix_metric_combo`), diverging color scale centered on 0 or 1
respectively and kept symmetric about that center the same way
`saxey_view`'s significance display is kept symmetric about zero: the shared
`ColorLevelsControl` (issue #32) with a "Color ±" field, clicking, dragging
and double-clicking the color bar. A metric switch sets it back to auto. This only makes sense for multiplicity 2: a
combination is then exactly one species pair `(s0, s1)`, `s0 <= s1`, and
`_combinations_to_matrix` fills both `matrix[s0, s1]` and `matrix[s1, s0]`
with the same value — the matrix is symmetric because the pair "A+B" and
"B+A" are the same combination, not two different ones. A combination of
three or more species has no such two-axis layout, so at any other
multiplicity the matrix is hidden in favor of an explanatory label
(`_matrix_unavailable_label`) instead of being drawn wrong or empty.

Species assignment uses `dataset.effective_ranges`, not `dataset.ranges` —
a species deselected in `species_selector_view.SpeciesSelectorView` is
excluded exactly as if its ranges were removed from the file
(`refresh_species_selection`, called by `main_window.py` when the
selection changes); events with an ion of that species are then excluded
from the analysis the same way an event with any other unranged ion
already is.
"""

from __future__ import annotations

import inspect
import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lime_apt.analysis.coevaporation import (
    CoevaporationAnalysis,
    coevaporation_analysis,
)
from lime_apt.app._busy import BusyThread
from lime_apt.app._color_levels_common import (
    SYMMETRIC,
    ColorLevelsControl,
    RangeColorBarItem,
    auto_half_width,
)
from lime_apt.app._compute_when_shown import ComputeWhenShownMixin
from lime_apt.app._error_common import ErrorBanner
from lime_apt.app._explanation_common import CollapsibleExplanation
from lime_apt.app._layout_metrics import page_layout
from lime_apt.app._number_fields import SpinBox
from lime_apt.app._plot_common import (
    CategoryAxisItem,
    default_diverging_colormap,
    on_theme_changed,
    restyle_axes,
    restyle_view,
)
from lime_apt.app._plot_export import control_parameters, register_plot
from lime_apt.app._shown_result import result_cleared, result_shown
from lime_apt.app._table_copy import install_table_copy
from lime_apt.app._table_sort import NumberItem, set_sorted_headers
from lime_apt.app._view_settings import ViewSettings
from lime_apt.core.ion_names import species_name as display_species_name
from lime_apt.core.number_format import format_number
from lime_apt.io.rrng import RrngData, assign_species

# The theme's default diverging colormap, like saxey_view.py's significance display
# (`default_diverging_colormap`: dark center in the dark theme, white in the light one),
# needed here for the same reason (see this module's docstring) — a sequential colormap
# would make the sign of a deviation from the matrix's center value unreadable once the
# levels are forced symmetric about it. There is no colormap menu here, so the matrix
# always follows the theme.

_MATRIX_METRICS = {
    "residual": ("Residual", 0.0),
    "enrichment": ("Enrichment", 1.0),
}


class CoevaporationWorker(BusyThread):
    """Assigns species and runs `coevaporation_analysis` for one multiplicity, off the GUI thread."""

    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        m_n: np.ndarray,
        mult: np.ndarray,
        event: np.ndarray,
        ranges: RrngData,
        multiplicity: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._m_n = m_n
        self._mult = mult
        self._event = event
        self._ranges = ranges
        self._multiplicity = multiplicity

    def run(self) -> None:
        try:
            species_index = assign_species(self._m_n, self._ranges, on_overlap="mark")
            result = coevaporation_analysis(
                species_index,
                self._mult,
                self._event,
                len(self._ranges.species_names),
                self._multiplicity,
            )
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        self.finished_result.emit(result)


def _combinations_to_matrix(combinations: np.ndarray, values: np.ndarray, n_species: int) -> np.ndarray:
    """Species-by-species matrix of `values`, for multiplicity-2 `combinations` only.

    `combinations[k]` must be `(s0, s1)` with `s0 <= s1` (as
    `coevaporation_analysis` returns them — a sorted, order-independent
    pair). Both `matrix[s0, s1]` and `matrix[s1, s0]` are set to
    `values[k]`, so the returned matrix is symmetric by construction —
    the pair "A+B" is the same combination as "B+A", there is no
    directionality to lose.

    Cells with neither an observed nor a sufficiently expected combination
    were dropped from `combinations`/`values` already (see
    `CoevaporationAnalysis`); those cells are left `NaN` here rather than
    filled with e.g. 0, so the display can show them as empty instead of a
    false "no deviation".
    """
    matrix = np.full((n_species, n_species), np.nan, dtype=np.float64)
    if combinations.size == 0:
        return matrix
    if combinations.shape[1] != 2:
        raise ValueError("a species-by-species matrix requires multiplicity-2 combinations")
    s0 = combinations[:, 0]
    s1 = combinations[:, 1]
    matrix[s0, s1] = values
    matrix[s1, s0] = values
    return matrix


class CoevaporationView(ComputeWhenShownMixin, QWidget):
    """Co-evaporation table and species-by-species matrix for one dataset and multiplicity."""

    EXPORT_VIEW_TITLE = "Co-evaporation"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._dataset = None
        self._worker: CoevaporationWorker | None = None
        self._last_result: CoevaporationAnalysis | None = None
        self._last_species_names: list[str] | None = None
        # The multiplicity of the computation running and of the result on display.
        self._computing_multiplicity: int | None = None
        self._last_multiplicity: int | None = None
        # The metric the matrix color scale was last set up for; a different one resets it.
        self._matrix_metric_shown: str | None = None

        self._no_ranges_label = QLabel(
            "No range file loaded. Co-evaporation analysis assigns ions to species from a "
            "range file — load one to see it."
        )
        self._no_ranges_label.setWordWrap(True)
        self._no_ranges_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._multiplicity_spin = SpinBox()
        self._multiplicity_spin.setRange(2, 2)
        self._multiplicity_spin.setValue(2)
        self._multiplicity_spin.setKeyboardTracking(False)
        self._multiplicity_spin.setToolTip(
            "Only events of this multiplicity are analyzed: each such event's sorted species "
            "multiset is one combination, compared against the multinomial expectation built "
            "from the per-species proportions among ions of this same multiplicity."
        )
        self._multiplicity_spin.valueChanged.connect(self._recompute)

        # Remembered across sessions (`_view_settings`): the multiplicity (restored once the
        # dataset has set its range) and the matrix value. Not the color range of the matrix.
        self._view_settings = ViewSettings(self)
        self._view_settings.add_control("multiplicity", self._multiplicity_spin, deferred=True)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Multiplicity:"))
        controls.addWidget(self._multiplicity_spin)
        controls.addWidget(self._view_settings.reset_button())
        controls.addStretch()

        self._explanation_label = CollapsibleExplanation(
            "Observed versus expected species combinations for events of the selected multiplicity.",
            "Expected counts come from a multinomial null hypothesis — species drawn independently onto "
            "events in proportion to their overall abundance among ions of this multiplicity, "
            "not from any co-evaporation effect. Residual is a standardized (z-like) measure of "
            "how certain a deviation from that null is; enrichment (observed/expected) is a "
            "separate measure of how large it is — a combination can be highly significant "
            "without being strongly enriched, or the reverse. Events containing an unranged or "
            "ambiguous ion are excluded entirely, not just that one ion. A species that evaporates "
            "with a delay after the pulse therefore loses events preferentially: its time of flight "
            "is measured from the pulse, so its m/n comes out wrong and its ions fall into peak "
            "tails or, as background, outside the ranges. Its residuals are then underestimated "
            "(user guide: Co-evaporation, \"Question and null hypothesis\"; see also Schiester et al. "
            "2025, Surf. Coat. Technol. 518, 132879, on out-of-sync co-evaporation). "
            "A systematic deficit "
            "of pure repeats of the same species (large negative residual) is evidence of "
            "detector dead time, not a real anti-correlation in evaporation — see the user guide: "
            "Dead time, \"Dead-time analysis: direct evidence\", and Co-evaporation, \"Reading the result\"."
        )
        self._explanation_label.set_code_reference("Co-evaporation")

        self._error_banner = ErrorBanner()

        highlight_font = QFont()
        highlight_font.setPointSize(highlight_font.pointSize() + 2)
        highlight_font.setBold(True)

        self._chi2_label = QLabel()
        self._chi2_label.setFont(highlight_font)
        self._chi2_label.setToolTip(
            "Reduced chi-square (chi2/df) for this multiplicity's table: close to 1 means the "
            "multinomial null describes the data well, much larger means the combinations "
            "deviate from it more than counting statistics alone would explain. df already "
            "accounts for the per-species proportions estimated from this same ion population "
            "(one fewer degree of freedom per species) — user guide: Co-evaporation, \"Overall statistic\"."
        )

        self._dropped_label = QLabel()
        self._dropped_label.setWordWrap(True)
        self._dropped_label.setToolTip(
            "Combinations that were neither observed nor reached this many expected events are "
            "omitted from the table entirely, to keep it from listing every combinatorially "
            "possible but practically irrelevant species multiset."
        )

        self._table = QTableWidget()
        install_table_copy(self._table)  # Ctrl+C / Copy: the selected cells as text (issue #118)
        self._table.setColumnCount(5)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        self._table.setToolTip(
            "Sorted by descending |residual| to begin with, so the most statistically conspicuous "
            "combinations — not necessarily the most enriched, or the most frequent — sort "
            "to the top. Click a column header to sort by that column (numbers as numbers, empty "
            "cells last), click again to reverse the order."
        )
        # Sorting by a click on a header (issue #119); the sorted column's header carries ▲ / ▼
        # (`_table_sort`). No column is sorted until one is clicked: the order is the |residual| one.
        self._table.setSortingEnabled(True)
        header = self._table.horizontalHeader()
        header.setSortIndicatorShown(False)
        header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        header.sortIndicatorChanged.connect(self._on_sort_changed)
        self._set_table_headers()

        self._matrix_metric_combo = QComboBox()
        for key, (label, _center) in _MATRIX_METRICS.items():
            self._matrix_metric_combo.addItem(label, userData=key)
        self._matrix_metric_combo.setToolTip(
            "Quantity shown by the matrix's color. Residual matches the table's Residual "
            "column; Enrichment matches its Enrichment column, but shown on a diverging scale "
            "centered on 1 (no enrichment) instead of the table's plain ratio."
        )
        self._matrix_metric_combo.currentIndexChanged.connect(self._update_matrix)
        self._view_settings.add_control("matrix_value", self._matrix_metric_combo)

        self._matrix_metric_label = QLabel("Matrix value:")
        matrix_controls = QHBoxLayout()
        matrix_controls.addWidget(self._matrix_metric_label)
        matrix_controls.addWidget(self._matrix_metric_combo)
        matrix_controls.addStretch()

        self._matrix_unavailable_label = QLabel(
            "A combination of more than two species is not a pair and cannot be shown as a "
            "species-by-species matrix."
        )
        self._matrix_unavailable_label.setWordWrap(True)
        self._matrix_unavailable_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Category axes: the species names turn where they no longer fit side by side (issue #58).
        self._matrix_plot = pg.PlotWidget(axisItems={"bottom": CategoryAxisItem("bottom"), "left": CategoryAxisItem("left")})
        self._matrix_plot.setLabel("bottom", "Species")
        self._matrix_plot.setLabel("left", "Species")
        matrix_view_box = self._matrix_plot.getViewBox()
        # The matrix is symmetric and both axes list the same species in the
        # same order, so a locked aspect ratio (unlike saxey_view's, see its
        # module docstring) has no continuous data range to stretch — it
        # just keeps each species' row/column cell square.
        matrix_view_box.setAspectLocked(True)
        matrix_view_box.invertY(True)

        self._matrix_image = pg.ImageItem()
        self._matrix_plot.addItem(self._matrix_image)

        self._matrix_color_bar = RangeColorBarItem(
            colorMap=pg.colormap.get(default_diverging_colormap(), source="matplotlib"),
            colorMapMenu=False,
        )
        self._matrix_color_bar.setImageItem(self._matrix_image, insert_in=self._matrix_plot.getPlotItem())
        # Symmetric about the metric's center: "Color ±" field, click, drag, double-click (#32).
        self._matrix_color_levels = ColorLevelsControl(self._matrix_color_bar, self)
        self._matrix_color_levels.add_to(matrix_controls)
        self._matrix_color_levels.set_scale(SYMMETRIC, center=0.0)

        # Around the matrix a scroll area: the matrix keeps the size at which every species name
        # has room (`_update_matrix_minimum`, issue #58) without raising the window's minimum size.
        self._matrix_species = 0
        self._matrix_scroll = QScrollArea()
        self._matrix_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._matrix_scroll.setWidgetResizable(True)
        self._matrix_scroll.setWidget(self._matrix_plot)
        matrix_view_box.sigResized.connect(self._update_matrix_minimum)

        self._matrix_container = QWidget()
        matrix_layout = QVBoxLayout(self._matrix_container)
        matrix_layout.setContentsMargins(0, 0, 0, 0)
        matrix_layout.addLayout(matrix_controls)
        matrix_layout.addWidget(self._matrix_scroll)
        matrix_layout.addWidget(self._matrix_unavailable_label)

        table_and_matrix = QHBoxLayout()
        table_and_matrix.addWidget(self._table, 1)
        table_and_matrix.addWidget(self._matrix_container, 1)

        self._content = QWidget()
        content_layout = QVBoxLayout(self._content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.addLayout(controls)
        content_layout.addWidget(self._error_banner)
        content_layout.addWidget(self._chi2_label)
        content_layout.addWidget(self._explanation_label)
        content_layout.addLayout(table_and_matrix)
        content_layout.addWidget(self._dropped_label)

        layout = page_layout(self)
        layout.addWidget(self._no_ranges_label)
        layout.addWidget(self._content)

        # Nothing has been computed yet, so neither the matrix nor its
        # "not a pair" explanation applies — both stay hidden until the
        # first _on_result (see _update_matrix).
        self._matrix_plot.setVisible(False)
        self._matrix_scroll.setVisible(False)
        self._matrix_metric_label.setVisible(False)
        self._matrix_metric_combo.setVisible(False)
        self._matrix_unavailable_label.setVisible(False)

        on_theme_changed(self._apply_theme)
        self._apply_theme()
        # Square cells (locked aspect ratio) in a square plot area.
        register_plot(self, self._matrix_plot, "Co-evaporation matrix", square=True)
        self._view_settings.restore()

    def plot_parameters(self) -> dict:
        """The settings that determine the matrix (issue #27, `_plot_export`), with the fixed
        arguments `coevaporation_analysis` is called with (its defaults)."""
        parameters = control_parameters([("Multiplicity", self._multiplicity_spin), ("Matrix value", self._matrix_metric_combo)])
        defaults = {
            name: param.default
            for name, param in inspect.signature(coevaporation_analysis).parameters.items()
            if param.default is not inspect.Parameter.empty
        }
        parameters["events"] = (
            "events of exactly this multiplicity; an event with an unranged or ambiguous ion is left out"
            if not defaults.get("include_unranged", False)
            else "events of exactly this multiplicity"
        )
        keys = {"min_expected": "minimum expected [events]"}
        parameters.update({keys.get(name, name.replace("_", " ")): value for name, value in defaults.items()})
        parameters["expectation"] = "multinomial, from the species fractions among the ions of this multiplicity"
        return parameters

    def _apply_theme(self, *_args) -> None:
        restyle_view(self._matrix_plot)
        restyle_axes(self._matrix_color_bar)
        self._matrix_color_bar.setColorMap(pg.colormap.get(default_diverging_colormap(), source="matplotlib"))

    def _update_matrix_minimum(self, *_args) -> None:
        """Keep the matrix at least as large as its species names need to be a line of text apart,
        turned if need be (`CategoryAxisItem.minimum_length`); the scroll area around it scrolls
        below that. The view range has the matrix plus pyqtgraph's auto-range padding, at most 10 %
        on each side, and with the locked aspect ratio the smaller side of the ViewBox decides."""
        plot = self._matrix_plot
        view_box = plot.getViewBox().geometry()
        if not self._matrix_species:
            plot.setMinimumSize(0, 0)
            return
        plot_item = plot.getPlotItem().geometry()
        if abs(plot_item.width() - plot.viewport().width()) > 1 or abs(plot_item.height() - plot.viewport().height()) > 1:
            # Not laid out in the widget: an export lays the plot out at a size of its own
            # (`_plot_export`), and a minimum from its ViewBox and the widget's size resized the
            # widget, which put the plot back to the screen's size in the middle of it (issue #83).
            return
        if view_box.width() < 40 or view_box.height() < 40:
            return  # no layout pass yet: the chrome cannot be measured
        side = plot.getAxis("bottom").minimum_length(self._matrix_species * 1.2)
        minimum = QSize(
            math.ceil(side + plot.width() - view_box.width()), math.ceil(side + plot.height() - view_box.height())
        )
        if abs(minimum.width() - plot.minimumWidth()) > 1 or abs(minimum.height() - plot.minimumHeight()) > 1:
            plot.setMinimumSize(minimum)

    def set_dataset(self, dataset) -> None:
        self._dataset = dataset
        self._clear_result()
        has_ranges = dataset.ranges is not None
        self._no_ranges_label.setVisible(not has_ranges)
        self._content.setVisible(has_ranges)
        if not has_ranges:
            return

        max_mult = int(np.max(dataset.epos.mult)) if dataset.epos.mult.size else 2
        self._multiplicity_spin.setRange(2, max(max_mult, 2))
        self._view_settings.restore_deferred()
        self._matrix_color_levels.reset_to_auto()
        self._recompute()

    def _clear_result(self) -> None:
        """Remove the result on display -- table, matrix, χ² and the note on omitted combinations
        -- back to the state before the first result: nothing of another dataset, and nothing older
        under the banner of a failed computation (issue #137, `_shown_result`)."""
        result_cleared(self)
        self._last_result = None
        self._last_species_names = None
        self._last_multiplicity = None
        self._chi2_label.setText("")
        self._dropped_label.setText("")
        self._table.setRowCount(0)
        self._matrix_image.clear()
        self._matrix_unavailable_label.setVisible(False)
        for widget in (self._matrix_plot, self._matrix_scroll, self._matrix_metric_label, self._matrix_metric_combo):
            widget.setVisible(True)

    def _on_worker_finished(self) -> None:
        # A bound method, not a lambda capturing `self`: the worker is the view's child, so a
        # lambda held by its signal would keep the view alive through Qt (see "Code conventions" in CONTRIBUTING.md).
        self._multiplicity_spin.setEnabled(True)

    def _recompute(self) -> None:
        if self._dataset is None or self._dataset.ranges is None:
            return
        if not self._shown_or_deferred("_recompute"):
            return
        if self._worker is not None and self._worker.isRunning():
            return

        self._error_banner.clear()
        self._multiplicity_spin.setEnabled(False)
        self._worker = CoevaporationWorker(
            self._dataset.epos.m_n,
            self._dataset.epos.mult,
            self._dataset.epos.event,
            self._dataset.effective_ranges,
            self._multiplicity_spin.value(),
            self,
        )
        self._computing_multiplicity = self._multiplicity_spin.value()
        self._worker.finished_result.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.start()

    def refresh_species_selection(self) -> None:
        """Recompute after a species was (de)selected elsewhere (`species_selector_view.py`).

        `_recompute` already reads `self._dataset.effective_ranges` fresh
        each time, so re-running it is all that's needed.
        """
        self._recompute()

    def _on_result(self, result: CoevaporationAnalysis) -> None:
        species_names = self._dataset.effective_ranges.species_names
        result_shown(self)
        self._last_result = result
        self._last_species_names = species_names
        self._last_multiplicity = self._computing_multiplicity

        reduced_chi2 = result.chi2 / result.df if result.df > 0 else float("nan")
        n_combinations = result.combinations.shape[0]
        self._chi2_label.setText(
            f"χ²/df = {_format_value(reduced_chi2)} (df = {result.df}, n = {n_combinations} combinations)"
        )

        self._dropped_label.setText(
            f"{format_number(result.n_dropped, grouped=True)} combinations below the expected-count threshold omitted "
            f"({format_number(result.dropped_expected, 1, grouped=True)} expected events total)."
        )

        order = np.argsort(-np.abs(result.residual))
        header = self._table.horizontalHeader()
        section, sort_order = header.sortIndicatorSection(), header.sortIndicatorOrder()
        self._table.setSortingEnabled(False)  # while filling: a row would move under the loop
        self._table.setRowCount(order.size)
        for row, k in enumerate(order):
            names = " + ".join(display_species_name(species_names[s]) for s in result.combinations[k])
            self._table.setItem(row, 0, QTableWidgetItem(names))
            for column, (text, value) in enumerate(
                [
                    (format_number(int(result.observed[k]), grouped=False), result.observed[k]),
                    (format_number(result.expected[k], 1, grouped=False), result.expected[k]),
                    (_format_value(result.residual[k]), result.residual[k]),
                    (f"{result.enrichment[k]:.2f}×", result.enrichment[k]),
                ],
                start=1,
            ):
                self._table.setItem(row, column, NumberItem(text, value, missing_last=True))
        self._table.setSortingEnabled(True)
        header.setSortIndicatorShown(False)  # `setSortingEnabled` shows it; the arrow is in the text
        if section >= 0:  # the user's sort stays when the table is filled again
            self._table.sortItems(section, sort_order)
        self._table.resizeColumnsToContents()

        self._update_matrix()

    def _on_sort_changed(self, _section: int, _order) -> None:
        self._set_table_headers()
        self._table.resizeColumnsToContents()  # room for the arrow in the header text

    def _set_table_headers(self) -> None:
        """The headers of the table, the sorted column's with its arrow."""
        set_sorted_headers(self._table, _TABLE_HEADERS)

    def _on_failed(self, message: str) -> None:
        self._clear_result()
        self._error_banner.show_error("Failed to compute co-evaporation analysis", message)

    def _update_matrix(self) -> None:
        """Redraw the species-by-species matrix from `self._last_result`, or hide it with an explanation.

        Only multiplicity-2 combinations are pairs and can be laid out as a
        species-by-species matrix at all (a triplet or higher-order
        combination has no two axes to put it on) — `self._matrix_plot` is
        hidden and `self._matrix_unavailable_label` shown instead whenever
        the result on display is not of multiplicity 2. Judged from the
        multiplicity that result was computed with (`_last_multiplicity`), not
        from the spin box, which may already show the next choice while its
        result is computed (or held back during a reset: a multiplicity-3
        result drawn as a matrix raised a ValueError), and not from
        `result.combinations`' shape: when every combination has
        been dropped for falling below the expected-count threshold (see
        `CoevaporationAnalysis`), that array is empty and one-dimensional
        even at multiplicity 2, which must still count as "a pair", just
        with nothing to show.
        """
        result = self._last_result
        species_names = self._last_species_names
        is_pair = result is not None and species_names is not None and self._last_multiplicity == 2

        self._matrix_plot.setVisible(is_pair)
        self._matrix_scroll.setVisible(is_pair)
        self._matrix_metric_label.setVisible(is_pair)
        self._matrix_metric_combo.setVisible(is_pair)
        self._matrix_unavailable_label.setVisible(not is_pair)
        self._matrix_color_levels.set_fields_visible(is_pair)
        if not is_pair:
            return

        metric = self._matrix_metric_combo.currentData() or "residual"
        _label, center = _MATRIX_METRICS[metric]
        if metric != self._matrix_metric_shown:
            self._matrix_color_levels.set_scale(SYMMETRIC, center=center)
            self._matrix_metric_shown = metric
        values = result.enrichment if metric == "enrichment" else result.residual

        n_species = len(species_names)
        matrix = _combinations_to_matrix(result.combinations, values, n_species)

        self._matrix_image.setImage(matrix, autoLevels=False)
        # Pixel i is centered on integer coordinate i, so a tick placed at
        # that same integer lines up with the cell it labels.
        self._matrix_image.setRect(-0.5, -0.5, n_species, n_species)

        ticks = [(i, display_species_name(name)) for i, name in enumerate(species_names)]
        self._matrix_plot.getAxis("bottom").setTicks([ticks])
        self._matrix_plot.getAxis("left").setTicks([ticks])
        self._matrix_species = n_species
        self._update_matrix_minimum()

        limit = auto_half_width(matrix, center)
        self._matrix_color_levels.set_auto_levels(center - limit, center + limit)
        self._matrix_color_bar.setLabel("left", _label.lower())

        self._matrix_plot.getViewBox().autoRange()


_TABLE_HEADERS = ["Species combination", "Observed", "Expected", "Residual", "Enrichment"]


def _format_value(value: float) -> str:
    return f"{value:.2f}" if math.isfinite(value) else "n/a"
