"""The "Multiplicity: from ... to ..." control shared by the views that restrict an analysis to
multiple events of some multiplicities (pair correlation, dead time; issue #30).

No analysis logic here (see "Code conventions" in CONTRIBUTING.md). Two spin boxes from 2 to the
dataset's largest multiplicity, defaulting to that full range, which every consumer treats as
"no restriction" (`current()` returns None) so the result is the unrestricted one. A single
multiplicity is from == to. "from" never exceeds "to": the box just edited pushes the other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSpinBox

from lime_apt.app._number_fields import SpinBox

if TYPE_CHECKING:
    from lime_apt.app._view_settings import ViewSettings

MIN_MULTIPLICITY = 2


class MultiplicityRangeControl(QObject):
    """A pair of spin boxes for an inclusive multiplicity range; `changed` fires once per edit."""

    changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.min_spin = SpinBox()
        self.max_spin = SpinBox()
        for spin in (self.min_spin, self.max_spin):
            spin.setRange(MIN_MULTIPLICITY, MIN_MULTIPLICITY)
            spin.setKeyboardTracking(False)
        self.min_spin.setToolTip("Lowest multiplicity of the multiple events included, at least 2.")
        self.max_spin.setToolTip(
            "Highest multiplicity of the multiple events included. The default is the largest "
            "multiplicity in the dataset, which includes every multiple event."
        )
        # Bound methods, not lambdas capturing `self` (see "Code conventions" in CONTRIBUTING.md).
        self.min_spin.valueChanged.connect(self._on_min_edited)
        self.max_spin.valueChanged.connect(self._on_max_edited)

    def add_to(self, layout: QHBoxLayout) -> None:
        """Add "Multiplicity: [from] to [to]" to a control row (as separate widgets, so
        `wrap_controls_row` keeps them together as one group)."""
        layout.addWidget(QLabel("Multiplicity:"))
        layout.addWidget(self.min_spin)
        layout.addWidget(QLabel("to"))
        layout.addWidget(self.max_spin)

    def set_largest_multiplicity(self, largest: int) -> None:
        """New dataset: range 2..`largest` (at least 2), reset to the full range. No `changed`."""
        largest = max(int(largest), MIN_MULTIPLICITY)
        for spin in (self.min_spin, self.max_spin):
            spin.blockSignals(True)
            spin.setRange(MIN_MULTIPLICITY, largest)
        self.min_spin.setValue(MIN_MULTIPLICITY)
        self.max_spin.setValue(largest)
        for spin in (self.min_spin, self.max_spin):
            spin.blockSignals(False)

    def current(self) -> tuple[int, int] | None:
        """The chosen `(lowest, highest)`, or None while it is the dataset's full range."""
        low, high = self.min_spin.value(), self.max_spin.value()
        if low <= self.min_spin.minimum() and high >= self.max_spin.maximum():
            return None
        return low, high

    def set_current(self, selection: tuple[int, int] | None) -> None:
        """Show `selection` (as `current()` returns it: `(low, high)`, or None for all) without
        emitting `changed`."""
        low, high = (self.min_spin.minimum(), self.max_spin.maximum()) if selection is None else selection
        for spin in (self.min_spin, self.max_spin):
            spin.blockSignals(True)
        self.min_spin.setValue(low)
        self.max_spin.setValue(high)
        for spin in (self.min_spin, self.max_spin):
            spin.blockSignals(False)

    def remember_in(self, settings: ViewSettings, key: str = "multiplicity") -> None:
        """Remember the chosen range with the view's `settings` (`_view_settings`), as `[lowest,
        highest]` (the full range is the default and not stored). Deferred: its bounds come from
        the dataset, so the view restores it after `set_largest_multiplicity`
        (`ViewSettings.restore_deferred`); a range beyond this dataset's largest multiplicity
        falls back to the full range."""
        settings.add_value(
            key, self._stored_form, self._apply_stored, self._check_stored, [self.changed],
            controls=[self.min_spin, self.max_spin], deferred=True,
        )  # fmt: skip

    def _stored_form(self) -> list[int] | None:
        current = self.current()
        return None if current is None else list(current)

    def _check_stored(self, value) -> str | None:
        if value is None:
            return None
        if not (isinstance(value, list) and len(value) == 2 and all(type(v) is int for v in value)):
            return "not [lowest, highest]"
        low, high = value
        if not MIN_MULTIPLICITY <= low <= high <= self.max_spin.maximum():
            return f"not within {MIN_MULTIPLICITY}..{self.max_spin.maximum()}"
        return None

    def _apply_stored(self, value: list[int] | None) -> None:
        self.set_current(None if value is None else (value[0], value[1]))
        self.changed.emit()

    def set_enabled(self, enabled: bool) -> None:
        self.min_spin.setEnabled(enabled)
        self.max_spin.setEnabled(enabled)

    def _on_min_edited(self, _value: int) -> None:
        self._on_edited(self.min_spin)

    def _on_max_edited(self, _value: int) -> None:
        self._on_edited(self.max_spin)

    def _on_edited(self, edited: QSpinBox) -> None:
        if self.min_spin.value() > self.max_spin.value():
            other = self.max_spin if edited is self.min_spin else self.min_spin
            other.blockSignals(True)
            other.setValue(edited.value())
            other.blockSignals(False)
        self.changed.emit()
