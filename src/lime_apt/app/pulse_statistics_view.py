"""Pulse statistics view: pulse-gap histogram and mean ion detection rate for one dataset.

Runs `lime_apt.analysis.spectrum.pulse_statistics` on a `QThread` (see
"Code conventions" in CONTRIBUTING.md); this module only calls that function and
displays its result, no analysis logic of its own. Needs only the raw
per-ion arrays (`pslep`, `mult`, `event`), not a range file — unlike
`composition_view`/`coevaporation_view`, this view is always available.

Corresponds to EPOSA's `plot 'PulseHistogram'` (legacy MATLAB
application): the distribution of `pslep`
(pulses elapsed since the previous event, including pulses that produced
no detected ion at all) over events, on a logarithmic y-axis since most
gaps are short and a linear axis would make the long tail invisible. The
legacy plot also overlays an exponential expectation curve; that overlay
was not asked for here and is not included.

The mean ion detection rate shown above the plot (`_rate_label`) is styled
like `composition_view`'s PMI/mean-fragment-size highlight box — same
`QFrame`, same bold enlarged font — for visual consistency between the
dataset-wide "headline number" boxes across views. It is a property of
*this measurement* (operator-set standing voltage and pulse rate/fraction),
not the instrument's fixed detection efficiency (CONTRIBUTING.md, "Code conventions"); the explanation label says so, since the two are easy to
conflate and are not interchangeable.

Zooming is that of `mass_spectrum_view` (issue #120): rectangle zoom
(`RectMode`, the accent-colored rubber band), zoom along one axis by dragging
beside it (`ZoomAxisItem` on both axes), Ctrl + wheel, right-button pan, and
"Reset zoom" or a double-click on the plot to see everything again.
The bin width of the histogram is a remembered setting (`_view_settings`):
"auto", its default, is the width the histogram always had -- one pulse per
bin, or the width that keeps it within `_MAX_BINS` bins. A chosen width is
raised to that one where it would give more bins than that, so one acquisition
pause cannot make the step curve millions of points long. Changing it rebins the
`pulse_gaps` already computed, on a thread of its own (`_RebinWorker`); the
statistics are not computed again.
Neither axis has a physical negative side (a pulse gap can't be negative,
and in log mode the y-coordinate is `log10(event count)`, floored at
`log10(1) = 0` for the smallest count a bin can actually have — the same
reasoning `mass_spectrum_view` uses for its own y floor), so
`ViewBox.setLimits(xMin=0.0, yMin=0.0)` keeps both.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtGui import QFont, QPalette
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lime_apt.analysis.spectrum import PulseStatistics, pulse_statistics
from lime_apt.app._busy import BusyThread
from lime_apt.app._compute_when_shown import HoldComputationsMixin
from lime_apt.app._error_common import ErrorBanner
from lime_apt.app._explanation_common import CollapsibleExplanation
from lime_apt.app._layout_metrics import PanelBackground, page_layout, set_padding
from lime_apt.app._number_fields import SpinBox
from lime_apt.app._plot_common import (
    ZOOM_TIP,
    DecadeLabelZoomAxisItem,
    IntegerZoomAxisItem,
    on_theme_changed,
    pan_with_right_drag,
    reset_on_double_click,
    restyle_view,
    set_rubber_band_color,
    theme_color,
)
from lime_apt.app._plot_export import register_plot
from lime_apt.app._shown_result import result_cleared, result_shown
from lime_apt.app._view_settings import ViewSettings
from lime_apt.core.number_format import format_number

# Caps the histogram's bin count so one abnormally large pulse gap (an
# acquisition pause) can't force a step curve with one point per pulse
# count all the way out to that single outlier. A real dataset's gaps are
# almost always small (single to a few hundred pulses at typical detection
# rates), so this cap is not reached in practice and every bin stays
# exactly one pulse wide; see `_pulse_gap_histogram`.
_MAX_BINS = 500


def _pulse_gap_histogram(pulse_gaps: np.ndarray, bin_width: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Histogram of `pulse_gaps`, one bin per pulse count unless that would exceed `_MAX_BINS`.

    `bin_width` (pulses; None or 0 for "auto") sets the width instead: the same bins as "auto" gives, or
    wider ones, never narrower -- the width that keeps the histogram within `_MAX_BINS` bins is the least.

    Returns `(edges, counts)`, `edges` one longer than `counts` as usual
    for histogram bin edges. `edges` always starts at 0, regardless of the
    data's own minimum, so the x-axis floor at 0 (see the module
    docstring) lines up with the first bin rather than clipping it.
    """
    if pulse_gaps.size == 0:
        return np.array([0.0, 1.0]), np.array([0])

    max_gap = int(pulse_gaps.max())
    bin_width = max(int(bin_width or 0), max(1, math.ceil((max_gap + 1) / _MAX_BINS)))
    edges = np.arange(0, max_gap + bin_width + 1, bin_width, dtype=np.float64)
    counts, edges = np.histogram(pulse_gaps, bins=edges)
    return edges, counts


class PulseStatisticsWorker(BusyThread):
    """Computes a `PulseStatistics` off the GUI thread."""

    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(self, pslep: np.ndarray, mult: np.ndarray, event: np.ndarray, parent=None) -> None:
        super().__init__(parent)
        self._pslep = pslep
        self._mult = mult
        self._event = event

    def run(self) -> None:
        try:
            result = pulse_statistics(self._pslep, self._mult, self._event)
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        self.finished_result.emit(result)


class _RebinWorker(BusyThread):
    """Bins the pulse gaps of a computed result again, for another bin width, off the GUI thread
    (a dataset of tens of millions of events takes a good part of a second)."""

    finished_result = Signal(object)  # (edges, counts)

    def __init__(self, pulse_gaps: np.ndarray, bin_width: int, parent=None) -> None:
        super().__init__(parent)
        self._pulse_gaps = pulse_gaps
        self._bin_width = bin_width

    def run(self) -> None:
        self.finished_result.emit(_pulse_gap_histogram(self._pulse_gaps, self._bin_width))


class PulseStatisticsView(HoldComputationsMixin, QWidget):
    """Pulse-gap histogram and mean ion detection rate for one dataset."""

    EXPORT_VIEW_TITLE = "Pulse statistics"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._dataset = None
        self._bin_width: float | None = None  # pulses per bin of the shown histogram
        self._worker: PulseStatisticsWorker | None = None
        self._result: PulseStatistics | None = None
        self._rebin_worker: _RebinWorker | None = None
        self._rebin_pending = False  # a width was chosen while the last rebinning ran

        self._explanation_label = CollapsibleExplanation(
            "Distribution of the pulse gaps between consecutive events.",
            "Distribution of pulses elapsed between consecutive events — how many pulses, "
            "including ones that produced no detected ion at all, separate one event from "
            "the next. Logarithmic y-axis: most gaps are short, and a linear axis would make "
            "the long tail invisible. The highlighted detection rate is a property of this "
            "measurement's operator-set standing voltage and pulse rate/fraction, not the "
            "instrument's fixed detection efficiency (user guide: Multiplicity, \"Comparability "
            "between instruments\") — the two are not the same thing and are not comparable across "
            "instruments. A gap of 1 is not always a pulse: after a large event the acquisition "
            "can write the rest of the burst as a new event with a gap of 1 (Multiplicity "
            "statistics, \"Events split across pulses\", measures that on this dataset). "
            "\"Bin width\" sets how many pulses a bar covers (\"auto\": one pulse, or as many as keep "
            "the histogram within 500 bars); drag a rectangle to zoom in, Ctrl + wheel zooms, "
            "\"Reset zoom\" or a double-click shows everything."
        )
        self._explanation_label.set_code_reference("Pulse statistics")

        self._bin_width_spin = SpinBox()
        self._bin_width_spin.setRange(0, 1_000_000)
        self._bin_width_spin.setSpecialValueText("auto")
        self._bin_width_spin.setSuffix(" pulses")
        self._bin_width_spin.setKeyboardTracking(False)
        self._bin_width_spin.setToolTip(
            "Width of a bin of the histogram, in pulses. \"auto\" (the minimum) is one pulse per bin, or "
            "the width that keeps the histogram within 500 bins when an acquisition pause makes one gap "
            "very long. A width you choose is raised to that where it would give more bins. Wider bins "
            "smooth the histogram and make the counts per bin larger; they do not change the events."
        )
        self._bin_width_spin.valueChanged.connect(self._on_bin_width_changed)

        self._reset_zoom_button = QPushButton("Reset zoom")
        self._reset_zoom_button.setToolTip("Show the whole histogram again. Or double-click the plot. " + ZOOM_TIP)
        self._reset_zoom_button.clicked.connect(self._reset_zoom)

        # Remembered across sessions (`_view_settings`); the zoom is not.
        self._view_settings = ViewSettings(self)
        self._view_settings.add_control("bin_width", self._bin_width_spin)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Bin width:"))
        controls.addWidget(self._bin_width_spin)
        controls.addWidget(self._reset_zoom_button)
        controls.addWidget(self._view_settings.reset_button())
        controls.addStretch()

        highlight_font = QFont()
        highlight_font.setPointSize(highlight_font.pointSize() + 4)
        highlight_font.setBold(True)

        self._rate_label = QLabel()
        self._rate_label.setWordWrap(True)
        self._rate_label.setFont(highlight_font)
        self._rate_label.setToolTip(
            "Total detected ions divided by total elapsed pulses (detected events plus "
            "pulses that produced nothing) over the whole acquisition."
        )

        self._highlight_frame = QFrame()
        self._highlight_frame.setFrameShape(QFrame.Shape.StyledPanel)
        # Painted (`PanelBackground`): the frame and each line on it, as the style sheet painted them
        # before (it reached the labels too, a QLabel being a QFrame; a label's alternate base is darker).
        # The style sheet keeps the style's frame from being drawn, which would also take 1-2 px of room.
        self._highlight_frame.setStyleSheet("QFrame { border: none; }")
        self._highlight_backgrounds = [
            PanelBackground(widget, QPalette.ColorRole.AlternateBase) for widget in (self._highlight_frame, self._rate_label)
        ]
        highlight_layout = QVBoxLayout(self._highlight_frame)
        set_padding(highlight_layout)
        highlight_layout.addWidget(self._rate_label)

        self._error_banner = ErrorBanner()

        # The count axis is logarithmic: numbers at the powers of ten only, like the mass spectrum (issue #128).
        self._plot = pg.PlotWidget(
            axisItems={"bottom": IntegerZoomAxisItem("bottom"), "left": DecadeLabelZoomAxisItem("left")}
        )
        self._plot.setLabel("bottom", "gap since previous event (pulses)")
        self._plot.setLabel("left", "count (events)")
        self._plot.setLogMode(y=True)
        self._plot.setToolTip(ZOOM_TIP)
        view_box = self._plot.getViewBox()
        view_box.setMouseMode(pg.ViewBox.RectMode)
        pan_with_right_drag(view_box)
        reset_on_double_click(view_box, self._reset_zoom)
        # See the module docstring: neither a negative pulse gap nor a
        # negative log10(event count) is physically meaningful.
        view_box.setLimits(xMin=0.0, yMin=0.0)

        self._curve = self._plot.plot(
            [0.0, 1.0], [0.0], stepMode="center", fillLevel=0, antialias=False
        )

        layout = page_layout(self)
        layout.addWidget(self._highlight_frame)
        layout.addWidget(self._error_banner)
        layout.addLayout(controls)
        layout.addWidget(self._explanation_label)
        layout.addWidget(self._plot)

        on_theme_changed(self._apply_theme)
        self._apply_theme()
        register_plot(self, self._plot, "Pulse-gap histogram")
        self._view_settings.restore()

    def plot_parameters(self) -> dict:
        """What determines the plot (issue #27, `_plot_export`); the view has no settings."""
        return {
            "events": "all events; the gap of an event is the pulse count recorded with its first ion",
            "bin width [pulses]": self._bin_width,
            "y-axis": "logarithmic",
        }

    def _apply_theme(self, *_args) -> None:
        restyle_view(self._plot)
        accent = theme_color("accent")
        set_rubber_band_color(self._plot.getViewBox(), accent)
        self._plot.getAxis("bottom").set_color(accent)
        self._plot.getAxis("left").set_color(accent)
        curve_color = accent
        self._curve.setPen(pg.mkPen(curve_color, width=1))
        self._curve.setBrush((*curve_color, 120))

    def _reset_zoom(self) -> None:
        self._plot.getViewBox().autoRange()

    def set_dataset(self, dataset) -> None:
        self._dataset = dataset
        self._clear_result()
        self._recompute()

    def _clear_result(self) -> None:
        """Remove the result on display: nothing of another dataset, and nothing older under the
        banner of a failed computation (issue #137, `_shown_result`)."""
        result_cleared(self)
        self._result = None
        self._bin_width = None
        self._rate_label.setText("")
        self._curve.clear()

    def _recompute(self) -> None:
        if self._dataset is None or (self._worker is not None and self._worker.isRunning()):
            return

        self._error_banner.clear()
        epos = self._dataset.epos
        self._worker = PulseStatisticsWorker(epos.pslep, epos.mult, epos.event, self)
        self._worker.finished_result.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_result(self, result: PulseStatistics) -> None:
        self._rate_label.setText(
            f"Mean ion detection rate: {_format_percent(result.mean_ions_per_pulse)} "
            f"({_format_value(result.mean_ions_per_pulse)} ions/pulse; "
            f"{format_number(result.n_ions, grouped=True)} ions over {format_number(result.total_pulses, grouped=True)} pulses)"
        )

        self._result = result
        result_shown(self)
        self._show_histogram(*_pulse_gap_histogram(result.pulse_gaps, self._bin_width_spin.value()))

    def _show_histogram(self, edges: np.ndarray, counts: np.ndarray) -> None:
        self._bin_width = float(edges[1] - edges[0])
        self._curve.setData(edges, counts, stepMode="center")
        self._plot.setXRange(float(edges[0]), float(edges[-1]), padding=0)

    def _on_bin_width_changed(self, _value: int) -> None:
        self._rebin()

    def _rebin(self) -> None:
        """Bin the pulse gaps again for the bin width chosen (nothing before a result)."""
        if self._result is None or self._held("_rebin"):
            return
        if self._rebin_worker is not None and self._rebin_worker.isRunning():
            self._rebin_pending = True  # started once this one has delivered, with the width then
            return
        self._rebin_worker = _RebinWorker(self._result.pulse_gaps, self._bin_width_spin.value(), self)
        self._rebin_worker.finished_result.connect(self._on_rebinned)
        self._rebin_worker.finished.connect(self._on_rebin_finished)
        self._rebin_worker.start()

    def _on_rebinned(self, payload) -> None:
        if self._result is None:
            return  # the result it rebinned is no longer on display (another dataset, a failure)
        self._show_histogram(*payload)

    def _on_rebin_finished(self) -> None:
        if self._rebin_pending:
            self._rebin_pending = False
            self._rebin()

    def _on_failed(self, message: str) -> None:
        self._clear_result()
        self._error_banner.show_error("Failed to compute pulse statistics", message)


def _format_percent(value: float) -> str:
    return f"{value:.3%}" if math.isfinite(value) else "n/a"


def _format_value(value: float) -> str:
    return f"{value:.4f}" if math.isfinite(value) else "n/a"
