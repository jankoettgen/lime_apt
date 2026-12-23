"""Collapsible section "Events split across pulses" of the multiplicity view (issue #28).

Shows the result of `lime_apt.analysis.split_events.split_event_diagnosis`: per class of the
multiplicity of the event before, how often the next pulse has an event and how the first hit of
that event lies in time relative to the last hit of the event before, against two controls; the
histogram of that time difference for one class with the shuffled control as a second curve; and
the share of late ions per multiplicity. It diagnoses whether the acquisition wrote large bursts
as two events in consecutive pulses. It corrects
nothing: no event is joined and no other view uses the result.

This module only displays. The computation runs in `SplitEventsWorker`, which the multiplicity
view owns and starts (a worker must be an attribute of its view: `main_window.py` finds the
workers of a dataset's views there when the dataset is closed), and only while the section is
expanded: collapsed, the default, it costs nothing.
"""

from __future__ import annotations

import inspect

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lime_apt.analysis.split_events import (
    DEFAULT_WINDOW_NS,
    LATE_QUANTILE,
    SplitEventDiagnosis,
    split_event_diagnosis,
)
from lime_apt.app._busy import BusyThread
from lime_apt.app._code_references import SPLIT_EVENTS_REFERENCE
from lime_apt.app._error_common import ErrorBanner
from lime_apt.app._explanation_common import CollapsibleExplanation
from lime_apt.app._layout_metrics import panel_splitter
from lime_apt.app._number_fields import DoubleSpinBox
from lime_apt.app._plot_common import (
    IntegerTickAxisItem,
    on_theme_changed,
    restyle_view,
    theme_color,
)
from lime_apt.app._plot_export import control_parameters, register_plot
from lime_apt.app._shown_result import result_cleared
from lime_apt.app._table_copy import install_table_copy
from lime_apt.app._view_settings import ViewSettings
from lime_apt.core.number_format import format_number

TITLE = "Events split across pulses"
# Height the expanded section keeps, so that its table and histogram stay readable; the
# multiplicity view scrolls where its window is too small for that.
EXPANDED_MIN_HEIGHT = 450

_SUMMARY = "Diagnosis: are large bursts written as two events in consecutive pulses? Nothing is corrected."
_DETAILS = (
    "On some LEAP 5000 XS datasets the event in the pulse directly after an event of eight or more hits "
    "continues the flight times of that event: all its hits are later than the last hit of the "
    "event before, and it often starts within tens of nanoseconds of it. Two pulses know nothing "
    "of each other's flight times, so such a pair is one burst that the acquisition wrote as two "
    "events; the pulse gap of 1 between them is then not a pulse. This section "
    "measures that on the dataset shown.\n\n"
    "For every event that has an event in the next pulse: the first hit of the following event "
    "minus the last hit of the event before (flight times, ns). The table gives, per multiplicity "
    "of the event before, how often the next pulse has an event at all, the share of following "
    "events that are entirely later, the share that starts within the window after the event "
    "before, and the share that starts within the window before its end. Each is given as "
    "measured, for the shuffled control (the same events before, each with the following event of "
    "another one of the class from the same twentieth of the measurement; five times, averaged) "
    "and, where it applies, for following events 2 to 10 pulses later, which no splitting can "
    "produce.\n\n"
    "How to read it. A split burst shows as more pairs after the end of the event before than "
    "the control has, together with fewer pairs before its end: the second part starts where the "
    "first ends. In the histogram that is a step at 0. An excess on both sides of 0 is something "
    "else: the same kind of ion has the same flight time in two pulses, so small events that "
    "follow each other show it without any splitting, and the excess can also be negative. "
    "\"Excess\" is the measured share within the window minus the shuffled control's, with its "
    "error over the twenty parts of the measurement. Where the signature is there, it is a lower "
    "bound on the share of following events that are second parts of a split burst: a second part "
    "may start later than the window, and the shuffled control is itself raised by the split "
    "bursts. The curve on the right is the share of ions with a flight time above the 90 % "
    "quantile of all ions, per multiplicity: the first part of a split burst lacks its late "
    "ions.\n\n"
    "This section shows the splitting; it corrects nothing. The multiplicity table above, the PME "
    "and every other view count the two parts as two events, and a pulse gap of 1 after a large "
    "event as a pulse. The PME is too low by this, but only slightly: only a part that is a "
    "single ion changes it, and it is too low by well under one percentage point "
    "(joining pairs after events of five hits and more), "
    "less than the error of the corrected PME from ε."
)

_HEADERS = [
    ("m before", "Multiplicity of the event before (the predecessor)."),
    ("Events", "Events of this multiplicity that have a following event in the file."),
    ("Next pulse (%)", "Share of them whose following event is in the directly following pulse, with its error."),
    ("Pairs", "Such pairs: an event of this multiplicity and the event in the next pulse."),
    (
        "Entirely later (%)",
        ("Share of the pairs in which every hit of the following event is later than the last hit of "
        "the event before: measured / shuffled control / following events 2 to 10 pulses later."),
    ),
    (
        "Starts after (%)",
        ("Share of the pairs in which the following event starts within the window after the last "
        "hit of the event before: measured / shuffled control / 2 to 10 pulses later."),
    ),
    (
        "Starts before (%)",
        ("Share of the pairs in which the following event starts within the window before the last "
        "hit of the event before: measured / shuffled control. Split bursts lower it."),
    ),
    (
        "Excess (%)",
        ("\"Starts after\", measured minus shuffled control, with its error over the twenty parts of "
        "the measurement. With fewer pairs before the end as well, a lower bound on the share of "
        "following events that are second parts of a split burst."),
    ),
]


def _percent(value: float, error: float | None = None) -> str:
    if not np.isfinite(value):
        return "–"
    if error is None:
        return f"{100 * value:.1f}"
    return f"{100 * value:.1f} ± {100 * error:.1f}" if np.isfinite(error) else f"{100 * value:.1f} ± –"


def class_label(low: int, high: int) -> str:
    """"8", "2–4" or "≥ 10" for a class of multiplicities (`high` -1 = no upper end)."""
    if high < 0:
        return f"≥ {low}"
    return str(low) if high == low else f"{low}–{high}"


class SplitEventsWorker(BusyThread):
    """Runs `split_event_diagnosis` off the GUI thread; emits `(dataset, window_ns, result)`."""

    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(self, dataset, window_ns: float, parent=None) -> None:
        super().__init__(parent)
        self._dataset = dataset
        self._window_ns = window_ns

    def run(self) -> None:
        try:
            epos = self._dataset.epos
            result = split_event_diagnosis(epos.tof, epos.event, epos.pslep, window_ns=self._window_ns)
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        self.finished_result.emit((self._dataset, self._window_ns, result))


# The keys of the diagnosis's fixed arguments in the export's [Parameters] (issue #142).
_DEFAULT_KEYS = {
    "mixes": "control mixes",
    "seed": "control seed",
    "n_blocks": "blocks",
    "histogram_range_ns": "histogram range [ns]",
    "bin_width_ns": "bin width [ns]",
}


class SplitEventsPanel(QWidget):
    """Header that expands to the table, the histogram and the late-ion curve. See the module docstring."""

    expanded_changed = Signal(bool)
    window_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._result: SplitEventDiagnosis | None = None

        self._header = QToolButton(self)
        self._header.setText(TITLE)
        self._header.setCheckable(True)
        self._header.setAutoRaise(True)
        self._header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._header.setArrowType(Qt.ArrowType.RightArrow)
        self._header.setToolTip(_SUMMARY + " Computed when opened.")
        self._header.toggled.connect(self._on_toggled)

        self._content = QWidget(self)
        self._content.setVisible(False)

        self._window_spin = DoubleSpinBox(self._content)
        self._window_spin.setRange(5.0, 500.0)
        self._window_spin.setDecimals(0)
        self._window_spin.setSingleStep(10.0)
        self._window_spin.setSuffix(" ns")
        self._window_spin.setValue(DEFAULT_WINDOW_NS)
        self._window_spin.setKeyboardTracking(False)
        self._window_spin.setToolTip(
            "Width of the window after (and before) the last hit of the event before, in which the "
            "start of the following event is counted. Changing it computes again."
        )
        self._window_spin.valueChanged.connect(self._on_window_changed)

        self._class_combo = QComboBox(self._content)
        self._class_combo.setToolTip("The multiplicity of the event before whose time differences the histogram shows.")
        self._class_combo.currentIndexChanged.connect(self._draw_histogram)

        self._status_label = QLabel(self._content)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Window:", self._content))
        controls.addWidget(self._window_spin)
        controls.addWidget(QLabel("Histogram for m before:", self._content))
        controls.addWidget(self._class_combo)
        controls.addWidget(self._status_label)
        controls.addStretch()

        self._explanation_label = CollapsibleExplanation(_SUMMARY, _DETAILS, self._content)
        self._explanation_label.set_reference(SPLIT_EVENTS_REFERENCE)
        self._error_banner = ErrorBanner(self._content)

        self._table = QTableWidget(self._content)
        install_table_copy(self._table)  # Ctrl+C / Copy: the selected cells as text (issue #118)
        self._table.setColumnCount(len(_HEADERS))
        self._table.setHorizontalHeaderLabels([label for label, _ in _HEADERS])
        for col, (_, tooltip) in enumerate(_HEADERS):
            self._table.horizontalHeaderItem(col).setToolTip(tooltip)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        self._table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._histogram_plot = pg.PlotWidget(self._content)
        self._histogram_plot.setLabel("bottom", "first hit of the following event − last hit of the event before", units="ns")
        self._histogram_plot.setLabel("left", "pairs per bin (% of the pairs)")
        self._histogram_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self._histogram_plot.setToolTip(
            "Filled: measured. Line: shuffled control. A step at 0 (few pairs before, many after) is "
            "the signature of bursts written as two events."
        )
        self._late_plot = pg.PlotWidget(self._content, axisItems={"bottom": IntegerTickAxisItem("bottom", minimum=1)})  # multiplicity from 1
        self._late_plot.setLabel("bottom", "multiplicity")
        self._late_plot.setLabel("left", "late ions (%)")
        self._late_plot.setToolTip(
            "Share of ions with a flight time above the 90 % quantile of all ions, per multiplicity of "
            "their event, with the error over events. The first part of a split burst lacks its late ions."
        )

        plots = panel_splitter(QSplitter(Qt.Orientation.Horizontal, self._content))
        plots.addWidget(self._histogram_plot)
        plots.addWidget(self._late_plot)
        plots.setStretchFactor(0, 2)
        plots.setStretchFactor(1, 1)
        body = panel_splitter(QSplitter(Qt.Orientation.Horizontal, self._content))
        body.addWidget(self._table)
        body.addWidget(plots)
        body.setStretchFactor(0, 1)
        body.setStretchFactor(1, 1)

        content_layout = QVBoxLayout(self._content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.addLayout(controls)
        content_layout.addWidget(self._error_banner)
        content_layout.addWidget(self._explanation_label)
        content_layout.addWidget(body, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._header, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self._content, 1)

        on_theme_changed(self._apply_theme)
        self._apply_theme()

    # --- state --------------------------------------------------------------------------------

    def is_expanded(self) -> bool:
        return self._header.isChecked()

    def collapsed_height(self) -> int:
        """The minimum height of the collapsed section: its header."""
        return self._header.minimumSizeHint().height()

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        if self.is_expanded():
            return QSize(hint.width(), max(hint.height(), EXPANDED_MIN_HEIGHT))
        return hint

    def set_expanded(self, expanded: bool) -> None:
        self._header.setChecked(expanded)

    def window_ns(self) -> float:
        return float(self._window_spin.value())

    def remember_settings(self, settings: ViewSettings) -> None:
        """Remember the window with the settings of the view the panel is part of
        (`_view_settings`). The multiplicity the histogram is for is not: its items come from the
        dataset."""
        settings.add_control("split_events/window", self._window_spin)

    def register_plots(self, owner: QWidget) -> None:
        """Register both plots for export (issue #27) as plots of `owner`, the view the panel is
        part of (it holds the dataset), with this panel's settings and theme handling."""
        # The result is the panel's, with its own banner (issue #137, `_shown_result`).
        register_plot(
            owner, self._histogram_plot, "Time to the following event", parameters=self.plot_parameters,
            restyle=self._apply_theme, result_holder=self,
        )  # fmt: skip
        register_plot(
            owner, self._late_plot, "Late ions per multiplicity", parameters=self.plot_parameters,
            restyle=self._apply_theme, result_holder=self,
        )  # fmt: skip

    def plot_parameters(self) -> dict:
        """The settings of the diagnosis: the panel's two, and the fixed ones it is computed with
        (the defaults of `split_event_diagnosis`, which the worker does not override)."""
        parameters = control_parameters([("Window", self._window_spin), ("Histogram for m before", self._class_combo)])
        defaults = {
            name: param.default
            for name, param in inspect.signature(split_event_diagnosis).parameters.items()
            if param.default is not inspect.Parameter.empty and name != "window_ns"
        }
        parameters.update({_DEFAULT_KEYS.get(name, name.replace("_", " ")): value for name, value in defaults.items()})
        parameters["late ions"] = f"flight time above the {LATE_QUANTILE:.0%} quantile of all ions"
        return parameters

    def result(self) -> SplitEventDiagnosis | None:
        return self._result

    def _on_toggled(self, expanded: bool) -> None:
        self._header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self._content.setVisible(expanded)
        self.expanded_changed.emit(expanded)

    def _on_window_changed(self) -> None:
        self.window_changed.emit()

    # --- what the view tells the panel ----------------------------------------------------------

    def show_computing(self) -> None:
        self._error_banner.clear()
        self._status_label.setText("Computing …")

    def show_error(self, message: str) -> None:
        self.clear()  # nothing older stays on display under the error (issue #137)
        self._error_banner.show_error("Failed to compute the diagnosis of split events", message)

    def clear(self) -> None:
        """No dataset, or another one whose result is not there yet."""
        result_cleared(self)
        self._result = None
        self._status_label.setText("")
        self._error_banner.clear()
        self._table.setRowCount(0)
        self._class_combo.blockSignals(True)
        self._class_combo.clear()
        self._class_combo.blockSignals(False)
        self._histogram_plot.clear()
        self._late_plot.clear()

    def show_result(self, result: SplitEventDiagnosis) -> None:
        self._result = result
        self._error_banner.clear()
        self._status_label.setText(
            f"Window {result.window_ns:g} ns; late ions: flight time above {result.late_threshold_ns:.0f} ns."
        )
        labels = [class_label(int(low), int(high)) for low, high in zip(result.class_low, result.class_high)]
        self._table.setRowCount(len(labels))
        for row, label in enumerate(labels):
            values = [
                label,
                format_number(int(result.n_predecessors[row]), grouped=False),
                _percent(result.next_pulse_fraction[row], result.next_pulse_fraction_err[row]),
                format_number(int(result.n_pairs[row]), grouped=False),
                " / ".join(
                    [
                        _percent(result.entirely_later[row], result.entirely_later_err[row]),
                        _percent(result.entirely_later_shuffled[row]),
                        _percent(result.entirely_later_later[row]),
                    ]
                ),
                " / ".join(
                    [
                        _percent(result.within[row], result.within_err[row]),
                        _percent(result.within_shuffled[row]),
                        _percent(result.within_later[row]),
                    ]
                ),
                f"{_percent(result.before[row])} / {_percent(result.before_shuffled[row])}",
                _percent(result.excess[row], result.excess_err[row]),
            ]
            for col, value in enumerate(values):
                self._table.setItem(row, col, QTableWidgetItem(value))
        self._table.resizeColumnsToContents()

        # Keep the class shown if it still exists; else the first class of eight or more hits
        # that has pairs (where the splitting was found), else the class with the most pairs.
        previous = self._class_combo.currentText()
        self._class_combo.blockSignals(True)
        self._class_combo.clear()
        self._class_combo.addItems(labels)
        if previous in labels:
            index = labels.index(previous)
        else:
            large = [i for i in range(len(labels)) if result.class_low[i] >= 8 and result.n_pairs[i] > 0]
            index = large[0] if large else int(np.argmax(result.n_pairs)) if len(labels) else -1
        self._class_combo.setCurrentIndex(index)
        self._class_combo.blockSignals(False)
        self._draw_histogram()
        self._draw_late_ions()

    # --- drawing --------------------------------------------------------------------------------

    def _apply_theme(self, *_args) -> None:
        restyle_view(self._histogram_plot)
        restyle_view(self._late_plot)
        if self._result is not None:
            self._draw_histogram()
            self._draw_late_ions()

    def _draw_histogram(self, *_args) -> None:
        self._histogram_plot.clear()
        result = self._result
        row = self._class_combo.currentIndex()
        if result is None or row < 0:
            return
        edges = result.bin_edges
        # Both curves as % of their own pairs, so that they can be compared.
        measured = 100 * result.histogram[row] / max(int(result.n_pairs[row]), 1)
        shuffled = 100 * result.histogram_shuffled[row] / max(int(result.n_pairs_shuffled[row]), 1)
        accent = theme_color("accent")
        self._histogram_plot.addLegend(offset=(-10, 10))
        self._histogram_plot.plot(
            edges, measured, stepMode="center", fillLevel=0, brush=(*accent[:3], 150), pen=pg.mkPen(accent), name="measured"
        )
        self._histogram_plot.plot(
            edges, shuffled, stepMode="center", pen=pg.mkPen(theme_color("neutral_curve"), width=2), name="shuffled control"
        )
        self._histogram_plot.addItem(pg.InfiniteLine(0.0, angle=90, pen=pg.mkPen(theme_color("guide_line"), style=Qt.PenStyle.DashLine)))
        view_box = self._histogram_plot.getViewBox()
        top = float(max(measured.max(initial=0.0), shuffled.max(initial=0.0)))
        view_box.setRange(xRange=(float(edges[0]), float(edges[-1])), yRange=(0.0, top * 1.05 if top else 1.0), padding=0)

    def _draw_late_ions(self) -> None:
        self._late_plot.clear()
        result = self._result
        if result is None or result.multiplicities.size == 0:
            return
        x = result.multiplicities.astype(float)
        y = 100 * result.late_fraction
        error = 100 * np.nan_to_num(result.late_fraction_err)
        color = theme_color("accent")
        self._late_plot.addItem(pg.ErrorBarItem(x=x, y=y, top=error, bottom=error, beam=0.3, pen=pg.mkPen(color)))
        self._late_plot.plot(x, y, pen=pg.mkPen(color), symbol="o", symbolSize=6, symbolBrush=color, symbolPen=None)
        self._late_plot.getViewBox().setRange(
            xRange=(0.0, float(x.max()) + 1.0), yRange=(0.0, float((y + error).max()) * 1.05 or 1.0), padding=0
        )
