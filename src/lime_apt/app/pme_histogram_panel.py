"""Collapsible section "PME histogram" of the 3D PME view (issue #152).

The histogram of the local PME (or PMI) of the valid voxels of the volume the 3D view shows: how the
voxel values are distributed -- one narrow peak for a uniform specimen, several peaks for regions
of different behavior, a tail of high values. Valid voxels are those that meet the minimum
occupancy; the others have no value and are left out. The distribution over ions is the
multiplicity tab's.

This module only displays. The values are the very array of the 3D view's result
(`MultiplicityVolume.pme_volume`) with the mask of its valid voxels (`scalar_field_index`), handed
over by the view (`show_values`); nothing is counted over the ions again. The histogram of the
default bin width arrives with the result, computed in the volume's worker
(`PmeVolumeWorker`, `lime_apt.analysis.multiplicity.voxel_value_histogram`) so that the main thread
does not wait for a volume of millions of voxels; only a changed bin width is histogrammed here, from
the same arrays (the mean and median do not depend on it and are kept).

Collapsed by default. Open or closed and the bin width are remembered like the other view settings
(the bin width with the view's `ViewSettings`, open or closed under its own key, as the settings
groups do: a reset of the settings leaves it).
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lime_apt.analysis.multiplicity import (
    VoxelHistogram,
    voxel_histogram_edges,
    voxel_value_histogram,
)
from lime_apt.app._explanation_common import CollapsibleExplanation
from lime_apt.app._number_fields import DoubleSpinBox
from lime_apt.app._plot_common import (
    ZOOM_TIP,
    on_theme_changed,
    pan_with_right_drag,
    reset_on_double_click,
    restyle_view,
    theme_color,
)
from lime_apt.app._plot_data import annotate_export
from lime_apt.app._settings_common import make_settings, settings_group_key

GROUP_KEY = "histogram"  # of the open/closed state, as the key of a settings group
DEFAULT_BIN_WIDTH = 0.01
PLOT_MIN_HEIGHT = 140
PLOT_MAX_HEIGHT = 260
COLLAPSED_TITLE = "PME histogram"

_SUMMARY = "Histogram of the PME of the valid voxels: how the voxel values are distributed."
_TOOLTIP = (
    "The local PME (or PMI) of every valid voxel of the 3D view, counted in bins of the bin width: a "
    "uniform specimen shows one narrow peak, regions of different behavior several, a tail of high values "
    "points to a part with many multiple events. Valid voxels are those that meet the minimum occupancy; the "
    "others have no value and are left out. Each voxel counts once, whatever its number of ions. The "
    "values are exactly those of the 3D view, from the same result. The distribution over ions is the "
    "Multiplicity tab's."
)


class PmeHistogramPanel(QWidget):
    """Header that expands to the plot, the bin width and the line of numbers. See the module docstring."""

    expanded_changed = Signal(bool)
    bin_width_changed = Signal(float)

    def __init__(self, view_name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state_key = settings_group_key(view_name, GROUP_KEY)
        self._values: np.ndarray | None = None
        self._valid: np.ndarray | None = None
        self._histogram: VoxelHistogram | None = None
        self._quantity_name = "PME"
        self._restoring = True  # a change of the header is not stored while it is being set from the outside

        self._header = QToolButton(self)
        self._header.setText(COLLAPSED_TITLE)
        self._header.setCheckable(True)
        self._header.setAutoRaise(True)
        self._header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._header.setArrowType(Qt.ArrowType.RightArrow)
        self._header.setToolTip(_TOOLTIP + " Click to show or hide it.")
        self._header.toggled.connect(self._on_toggled)

        self._content = QWidget(self)
        self._content.setVisible(False)

        self._bin_width_spin = DoubleSpinBox(self._content)
        self._bin_width_spin.setDecimals(3)
        self._bin_width_spin.setRange(0.001, 0.5)
        self._bin_width_spin.setSingleStep(0.005)
        self._bin_width_spin.setValue(DEFAULT_BIN_WIDTH)
        self._bin_width_spin.setKeyboardTracking(False)
        self._bin_width_spin.setToolTip(
            "Width of a bin, as a fraction of the PME (0 to 1): 0.01 gives 100 bins. Narrower bins show more "
            "detail but fewer voxels per bin, so the histogram gets noisier. Counts the voxels again from the "
            "result shown; nothing is computed over the ions."
        )
        self._bin_width_spin.valueChanged.connect(self._on_bin_width_changed)

        self._status_label = QLabel(self._content)
        self._status_label.setWordWrap(True)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Bin width:", self._content))
        controls.addWidget(self._bin_width_spin)
        controls.addStretch()

        # Its own card, as the multiplicity view's section has: the controls above it, the plot below.
        self._explanation_label = CollapsibleExplanation(_SUMMARY, _TOOLTIP, self._content)

        self._plot = pg.PlotWidget(self._content)
        self._plot.setMinimumHeight(PLOT_MIN_HEIGHT)
        self._plot.setMaximumHeight(PLOT_MAX_HEIGHT)
        self._plot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._plot.getAxis("bottom").enableAutoSIPrefix(False)
        self._plot.getAxis("left").enableAutoSIPrefix(False)
        self._plot.setLabel("left", "voxels")
        self._plot.setToolTip(_TOOLTIP + "\n" + ZOOM_TIP)
        self._plot.setMouseEnabled(x=True, y=True)
        reset_on_double_click(self._plot.getViewBox(), self._reset_range)
        pan_with_right_drag(self._plot.getViewBox())
        self._curve = self._plot.plot([0.0, 1.0], [0.0], stepMode="center", fillLevel=0, antialias=False)

        content_layout = QVBoxLayout(self._content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.addLayout(controls)
        content_layout.addWidget(self._explanation_label)
        content_layout.addWidget(self._plot, 1)
        content_layout.addWidget(self._status_label)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._header, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self._content, 1)

        self._set_quantity_labels()
        on_theme_changed(self._apply_theme)
        self._apply_theme()
        # Open or closed is remembered under a key of its own, as a settings group's is (not among the
        # analysis settings a reset sets back).
        self._restoring = True
        self._header.setChecked(bool(make_settings().value(self._state_key, False, type=bool)))
        self._restoring = False

    # --- state ------------------------------------------------------------------------------------

    def title(self) -> str:
        return self._header.text()

    def plot_widget(self) -> pg.PlotWidget:
        return self._plot

    def bin_width_spin(self) -> DoubleSpinBox:
        return self._bin_width_spin

    def is_expanded(self) -> bool:
        return self._header.isChecked()

    def set_expanded(self, expanded: bool, *, remember: bool = True) -> None:
        """Open or close the section; `remember=False` leaves what is stored (a test, a script)."""
        self._restoring = not remember
        try:
            self._header.setChecked(expanded)
        finally:
            self._restoring = False

    def bin_width(self) -> float:
        return float(self._bin_width_spin.value())

    def values(self) -> np.ndarray | None:
        """The array the histogram is of: the 3D view's own volume of values (None without a result)."""
        return self._values

    def valid(self) -> np.ndarray | None:
        return self._valid

    def counts(self) -> np.ndarray:
        """Voxels per bin (empty without a result)."""
        return np.zeros(0, dtype=np.int64) if self._histogram is None else self._histogram.counts

    def edges(self) -> np.ndarray:
        return np.zeros(0) if self._histogram is None else self._histogram.edges

    def histogram(self) -> VoxelHistogram | None:
        return self._histogram

    def status_text(self) -> str:
        return self._status_label.text()

    def empty_text(self) -> str:
        """What stands in place of a histogram that is not there (the 2D display)."""
        return self._status_label.text() if self._histogram is None else ""

    def set_quantity(self, name: str) -> None:
        """"PME" or "PMI": what the voxels hold (the 3D view's quantity)."""
        self._quantity_name = name
        self._set_quantity_labels()
        self._draw()

    def _set_quantity_labels(self) -> None:
        self._header.setText(f"{self._quantity_name} histogram")
        self._plot.setLabel("bottom", self._quantity_name)

    # --- what the view tells the panel -------------------------------------------------------------

    def show_values(self, values: np.ndarray, valid: np.ndarray, histogram: VoxelHistogram | None = None) -> None:
        """Show the histogram of `values[valid]`, the 3D view's volume and its mask of valid voxels (kept
        as they are, no copy). `histogram`, if the worker has computed it for the bin width in force, is
        taken as it is; else it is computed here."""
        self._values, self._valid = values, valid
        width = self.bin_width()
        if histogram is not None and np.array_equal(histogram.edges, voxel_histogram_edges(width)):
            self._histogram = histogram
        else:
            self._histogram = voxel_value_histogram(values, width, valid)
        self._draw()

    def show_nothing(self, text: str = "") -> None:
        """No result to show (another dataset, a failure, the 2D display); `text` says why, if it needs saying."""
        self._values = self._valid = self._histogram = None
        self._status_label.setText(text)
        self._draw()

    def _on_bin_width_changed(self, _value: float) -> None:
        if self._values is not None and self._histogram is not None:
            # Same arrays; n, mean and median do not depend on the bin width and are kept.
            old = self._histogram
            new = voxel_value_histogram(
                self._values, self.bin_width(), self._valid, statistics=(old.n_valid, old.mean, old.median)
            )
            self._histogram = new
            self._draw()
        self.bin_width_changed.emit(self.bin_width())

    def _on_toggled(self, expanded: bool) -> None:
        if not self._restoring:
            make_settings().setValue(self._state_key, expanded)
        self._header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self._content.setVisible(expanded)
        if expanded and self._histogram is not None:
            self._reset_range()
        self.expanded_changed.emit(expanded)

    # --- drawing ------------------------------------------------------------------------------------

    def _apply_theme(self, *_args) -> None:
        restyle_view(self._plot)
        accent = theme_color("accent")
        self._curve.setPen(pg.mkPen(accent))
        self._curve.setBrush((*accent[:3], 150))

    def _draw(self) -> None:
        histogram = self._histogram
        if histogram is None:
            self._curve.setData([0.0, 1.0], [0.0], stepMode="center")
            return
        self._curve.setData(histogram.edges, histogram.counts, stepMode="center")
        annotate_export(self._curve, y_name="voxels")
        name = self._quantity_name
        n = histogram.n_valid
        self._status_label.setText(
            f"{n} valid voxels, mean {name} {histogram.mean:.3f}, median {histogram.median:.3f}"
            if n
            else "No valid voxel: none reaches the minimum occupancy."
        )
        self._reset_range()

    def _reset_range(self) -> None:
        histogram = self._histogram
        view_box = self._plot.getViewBox()
        if histogram is None:
            return
        top = float(histogram.counts.max(initial=0))
        view_box.setRange(
            xRange=(0.0, float(histogram.edges[-1])), yRange=(0.0, top * 1.05 if top else 1.0), padding=0
        )
