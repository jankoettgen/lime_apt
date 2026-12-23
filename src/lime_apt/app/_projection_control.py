"""The projection controls shared by the field and the 3D PME views (issues #72, #76).

"View: Top (x–y) | Side" and, for a side view, the angle θ about z (0-180°, with buttons for 0°
and 90°), labelled and explained alike in both views so their maps can be compared directly; the
field view puts "Detector" (its detector map, the default there) in front of the two. What the
views compute from it is `lime_apt.core.projection.Projection`; this module only holds the
controls, their texts and their registration with the view's `ViewSettings`.

A change of the view is announced at once (`changed`); a change of θ only while the side view
is chosen (in the top view θ means nothing). The spin box takes a typed value on Enter
(`setKeyboardTracking(False)`); every step of the mouse wheel or the arrows is a change of its
own, which the views answer by cancelling the computation running and starting the new one.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QComboBox, QLabel, QPushButton, QWidget

from lime_apt.app._number_fields import DoubleSpinBox
from lime_apt.core.projection import SIDE, THETA_MAX, THETA_MIN, TOP, Projection

DETECTOR = "detector"
VIEW_LABEL = "View:"
THETA_LABEL = "θ:"

VIEW_TOOLTIP = (
    "Top (x–y): every ion projected onto the x–y plane, summed along z. Side: every ion projected "
    "onto a vertical plane at the angle θ about the z axis, summed across it: horizontal axis "
    "u = x·cos θ + y·sin θ, vertical axis z. Both in nm, 1 nm across = 1 nm up. A projection sums "
    "whatever lies behind each other: a thin layer shows sharply only when viewed along its plane."
)
DETECTOR_TOOLTIP = (
    " Detector: the map in detector coordinates (mm), optionally in sections of the measurement; "
    "not a projection of the reconstruction."
)
THETA_TOOLTIP = (
    "Angle of the side view about the z axis. 0°: the x–z plane (looking along +y, x to the right); "
    "90°: the y–z plane (looking along −x, y to the right). θ and θ + 180° are mirror images, so 0° "
    "to 180° covers every side. Each step recomputes the map; a computation running is cancelled."
)

EXPLANATION = (
    "Projection. Top (x–y) sums every ion along z onto the x–y plane; Side sums every ion along the "
    "direction w = −x·sin θ + y·cos θ onto the plane of u = x·cos θ + y·sin θ (to the right) and z "
    "(upward), θ = 0° being the x–z plane and 90° the y–z plane. Pixels are squares of the pixel size "
    "in nm from the smallest coordinate of all ions, with equal scales on both axes; the field and "
    "the PME maps of the same pixel size share their pixels. Structures behind each other add up: an "
    "interface shows sharply only when viewed along its plane, and a map's contrast is diluted by "
    "everything else along the line of sight."
)


class ProjectionControl(QObject):
    """The view combo, the θ spin box and the 0°/90° buttons, made with `owner` as parent; see the
    module docstring. `detector`: offer "Detector" first and make it the default."""

    changed = Signal()

    def __init__(self, owner: QWidget, *, detector: bool = False) -> None:
        super().__init__(owner)
        self._owner = owner
        self._enabled = True
        self.view_combo = QComboBox(owner)
        if detector:
            self.view_combo.addItem("Detector", userData=DETECTOR)
        self.view_combo.addItem("Top (x–y)", userData=TOP)
        self.view_combo.addItem("Side", userData=SIDE)
        self.view_combo.setToolTip(VIEW_TOOLTIP + (DETECTOR_TOOLTIP if detector else ""))
        self.theta_spin = DoubleSpinBox(owner)
        self.theta_spin.setRange(THETA_MIN, THETA_MAX)
        self.theta_spin.setDecimals(1)
        self.theta_spin.setSingleStep(1.0)
        self.theta_spin.setSuffix(" °")
        self.theta_spin.setKeyboardTracking(False)
        self.theta_spin.setToolTip(THETA_TOOLTIP)
        self.zero_button = QPushButton("0°", owner)
        self.zero_button.setToolTip("Side view at θ = 0°: the x–z plane.")
        self.ninety_button = QPushButton("90°", owner)
        self.ninety_button.setToolTip("Side view at θ = 90°: the y–z plane.")
        for button in (self.zero_button, self.ninety_button):
            button.setMaximumWidth(button.fontMetrics().horizontalAdvance("90°") + 24)
        self.view_combo.currentIndexChanged.connect(self._on_view_changed)
        self.theta_spin.valueChanged.connect(self._on_theta_changed)
        self.zero_button.clicked.connect(self._on_zero)
        self.ninety_button.clicked.connect(self._on_ninety)
        self._update_enabled()

    # --- reading and setting ------------------------------------------------------------------

    def view(self) -> str:
        """`DETECTOR`, `TOP` or `SIDE`."""
        return self.view_combo.currentData()

    def theta(self) -> float:
        return float(self.theta_spin.value())

    def projection(self) -> Projection | None:
        """The projection chosen, None for the detector map."""
        view = self.view()
        return None if view == DETECTOR else Projection(view, self.theta() if view == SIDE else 0.0)

    def set_choice(self, view: str, theta: float) -> None:
        """Set view and θ without announcing it (a view sets its controls back to a result)."""
        for widget in (self.view_combo, self.theta_spin):
            widget.blockSignals(True)
        try:
            self.view_combo.setCurrentIndex(self.view_combo.findData(view))
            self.theta_spin.setValue(theta)
        finally:
            for widget in (self.view_combo, self.theta_spin):
                widget.blockSignals(False)
        self._update_enabled()

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable the whole control (θ and its buttons only in the side view)."""
        self._enabled = enabled
        self._update_enabled()

    # --- layout and settings ------------------------------------------------------------------

    def add_to(self, layout) -> None:
        """Add "View:" with its combo and "θ:" with its spin box and buttons to a control row."""
        layout.addWidget(QLabel(VIEW_LABEL, self._owner))
        layout.addWidget(self.view_combo)
        layout.addWidget(QLabel(THETA_LABEL, self._owner))
        layout.addWidget(self.theta_spin)
        layout.addWidget(self.zero_button)
        layout.addWidget(self.ninety_button)

    def register(self, view_settings) -> None:
        """Remember view and θ with the view's `ViewSettings` (not dataset-dependent)."""
        view_settings.add_control("projection_view", self.view_combo)
        view_settings.add_control("projection_theta", self.theta_spin)

    def parameters(self) -> dict:
        """The projection for an export's parameters."""
        view = self.view()
        if view == DETECTOR:
            return {"View": "detector"}
        parameters = {"View": "top (x–y)" if view == TOP else "side"}
        if view == SIDE:
            parameters["θ [°]"] = self.theta()
        return parameters

    # --- slots --------------------------------------------------------------------------------

    def _update_enabled(self) -> None:
        self.view_combo.setEnabled(self._enabled)
        side = self._enabled and self.view() == SIDE
        for widget in (self.theta_spin, self.zero_button, self.ninety_button):
            widget.setEnabled(side)

    def _on_view_changed(self, _index: int) -> None:
        self._update_enabled()
        self.changed.emit()

    def _on_theta_changed(self, _value: float) -> None:
        if self.view() == SIDE:
            self.changed.emit()

    def _on_zero(self) -> None:
        self.theta_spin.setValue(0.0)

    def _on_ninety(self) -> None:
        self.theta_spin.setValue(90.0)
