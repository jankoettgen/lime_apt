"""The quantities of the interface view's proxigram (issue #148): which are chosen, the button that
chooses them, the curves computed for them and their data export.

No analysis logic here (see "Code conventions" in CONTRIBUTING.md): the curves come from
`lime_apt.analysis.proxigram_quantities`.

**The selection** is a plain dict, stored as it is among the view's remembered settings
(`_view_settings`): `{"pme": bool, "ions": [species names], "elements": [element symbols]}` -- the
local PME, the concentration of any ranged ions among the ranged ions, and the atomic composition of
any elements, decomposed from the ions as the Composition tab does. Ions and elements are remembered
by name, as the range file writes them: a name the current range file does not have is kept but not
shown or computed, and comes back with a range file that has it. A remembered setting of the single
"Proxigram quantity" before (`"concentration"`) becomes `{"pme": False, ..., "target species": True}`:
the ion of the target species, filled in by name once a dataset's species are known.

**Shown** in a fixed order: the local PME, then the ions in the order of the range file, then the
elements in the order of their symbols (`element_atoms`). The first one is the proxigram's "first
quantity": the one whose curve the view, its result and a data export of a single quantity treat as
"the proxigram" (`ProxigramCurves`), as before there were several.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QEvent, QObject, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QToolButton, QWidget

from lime_apt.analysis.proxigram_quantities import ELEMENT, ION, PME, Quantity
from lime_apt.app._plot_data import Series, column_name, table_of
from lime_apt.core.ion_names import species_name as display_species_name

PME_KEY = "pme"
IONS_KEY = "ions"
ELEMENTS_KEY = "elements"
TARGET_KEY = "target species"  # from the old setting: the target species' ion, filled in by name
DEFAULT_SELECTION = {PME_KEY: True, IONS_KEY: [], ELEMENTS_KEY: []}

PME_TEXT = "Local PME"
PME_COLUMN = "PME fraction"  # the data export's column, as before there were several quantities
NOTHING_TEXT = "None"
# The button's text names at most this many quantities; more are counted.
MAX_NAMED = 3


def default_selection() -> dict:
    return copy.deepcopy(DEFAULT_SELECTION)


def selection_problem(value) -> str | None:
    """Why `value` is not a selection (None if it is): for a stored setting (`ViewSettings`)."""
    if not isinstance(value, dict):
        return "not a selection"
    if set(value) - {PME_KEY, IONS_KEY, ELEMENTS_KEY, TARGET_KEY} or not {PME_KEY, IONS_KEY, ELEMENTS_KEY} <= set(value):
        return "not a selection of the proxigram's quantities"
    if not isinstance(value[PME_KEY], bool) or not isinstance(value.get(TARGET_KEY, False), bool):
        return "not true/false"
    for key in (IONS_KEY, ELEMENTS_KEY):
        names = value[key]
        if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
            return f"{key}: not a list of names"
    return None


@dataclass(frozen=True)
class ShownQuantity:
    """One quantity as the view shows and exports it: `quantity` (the analysis' `Quantity`), `name`
    (the range file's species name or element symbol; "" for PME), `label` (the legend's text),
    `column` (the data export's column of its fraction) and `description` (the parameter "Proxigram
    quantity" of an export)."""

    quantity: Quantity
    name: str
    label: str
    column: str
    description: str

    @property
    def kind(self) -> str:
        return self.quantity.kind


def shown_quantities(selection: dict, species_names, elements) -> tuple[ShownQuantity, ...]:
    """The quantities of `selection` that the current range file has (`species_names`: its species,
    in order; `elements`: the symbols of its decomposition, `element_atoms`), in the order shown."""
    out = []
    if selection.get(PME_KEY):
        out.append(ShownQuantity(Quantity(PME), "", PME_TEXT, PME_COLUMN, PME_TEXT))
    ions = set(selection.get(IONS_KEY, ()))
    for index, name in enumerate(species_names or ()):
        if name in ions:
            shown = display_species_name(name)
            out.append(ShownQuantity(
                Quantity(ION, index), name, f"{shown} (ion)", f"{shown} concentration fraction", f"{shown} concentration",
            ))  # fmt: skip
    wanted = set(selection.get(ELEMENTS_KEY, ()))
    for index, element in enumerate(elements or ()):
        if element in wanted:
            out.append(ShownQuantity(
                Quantity(ELEMENT, index), element, f"{element} (element)", f"{element} atomic fraction",
                f"{element} atomic fraction (decomposed)",
            ))  # fmt: skip
    return tuple(out)


def describe(shown: tuple[ShownQuantity, ...]) -> str:
    """The value of the parameter "Proxigram quantity": what is shown, `PME_TEXT` alone as before."""
    return "; ".join(q.description for q in shown) if shown else NOTHING_TEXT


@dataclass
class ProxigramCurves:
    """The proxigram of every shown quantity (`shown`, in order; `curves` one each, from
    `lime_apt.analysis.proxigram_quantities`). `edges`, `fraction`, `n_ions` and `fraction_err` are
    those of the first quantity's curve: "the proxigram" of the code that knows one quantity only."""

    shown: tuple[ShownQuantity, ...]
    curves: tuple

    def __post_init__(self) -> None:
        if not self.shown or len(self.shown) != len(self.curves):
            raise ValueError("a proxigram needs one curve per quantity, and at least one")

    @property
    def first(self):
        return self.curves[0]

    @property
    def edges(self) -> np.ndarray:
        return self.first.edges

    @property
    def fraction(self) -> np.ndarray:
        return self.first.fraction

    @property
    def n_ions(self) -> np.ndarray:
        return self.first.n_ions

    @property
    def fraction_err(self) -> np.ndarray:
        return self.first.fraction_err

    def curve_of(self, kind: str, name: str = ""):
        """The curve of the quantity of `kind` and `name`, or None."""
        for shown, curve in zip(self.shown, self.curves, strict=True):
            if shown.kind == kind and shown.name == name:
                return curve
        return None


def shown_bins(curve, min_ions: int) -> np.ndarray:
    """The bins of `curve` that are shown: a finite value and error, at least `min_ions` ions (for a
    concentration or composition: ranged ions)."""
    return np.isfinite(curve.fraction) & np.isfinite(curve.fraction_err) & (curve.n_ions >= min_ions)


def quantities_table(curves: ProxigramCurves, min_ions: int, x_label: str, x_unit: str):
    """The data export of several quantities (issue #148): one row per bin that shows any of them,
    the bin center, then per quantity its fraction and error (empty where that quantity's bin is not
    shown). The first quantity's columns are named as before there were several (its fraction's
    column and "error"), every further one's error column is "<its column> error"."""
    edges = curves.edges
    centers = (edges[:-1] + edges[1:]) / 2.0
    shown = [shown_bins(curve, min_ions) for curve in curves.curves]
    rows = np.logical_or.reduce(shown)
    columns = {column_name("x", x_unit): centers[rows]}
    for k, (quantity, curve, mask) in enumerate(zip(curves.shown, curves.curves, shown, strict=True)):
        columns[quantity.column] = np.where(mask, curve.fraction, np.nan)[rows]
        columns["error" if k == 0 else f"{quantity.column} error"] = np.where(mask, curve.fraction_err, np.nan)[rows]
    series = Series("", "curve", columns, centers[rows], None)
    return table_of([series], {"x": x_label, "y": "; ".join(q.column for q in curves.shown)})


class _KeepMenuOpen(QObject):
    """Keeps a menu open when one of its check boxes is clicked, to choose several in a row. An
    event filter on a plain `QMenu`, not a subclass: the menu is a top-level window of its own, and
    the test suite's leftover guard names every LIME widget class among those."""

    def eventFilter(self, menu, event) -> bool:
        if event.type() == QEvent.Type.MouseButtonRelease:
            action = menu.activeAction()
            if action is not None and action.isEnabled() and action.isCheckable():
                action.trigger()
                return True
        return False


class QuantityButton(QToolButton):
    """The proxigram's quantities, chosen in a menu of check boxes: "Local PME", every ion of the
    range file and every element of its decomposition. `changed` when the user changed the selection
    (or `set_selection` did); `set_choices` puts in the dataset's ions and elements and changes no
    selection."""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._menu = QMenu(self)
        self._keep_open = _KeepMenuOpen(self._menu)
        self._menu.installEventFilter(self._keep_open)
        self.setMenu(self._menu)
        self._selection = default_selection()
        self._species: list[str] = []
        self._elements: list[str] = []
        self._rebuild()

    def selection(self) -> dict:
        return copy.deepcopy(self._selection)

    def set_selection(self, value: dict) -> None:
        value = copy.deepcopy(value)
        if value == self._selection:
            return
        self._selection = value
        self._rebuild()
        self.changed.emit()

    def set_choices(self, species_names, elements) -> None:
        """The ions (the range file's species names, in order) and elements to choose from."""
        self._species = list(species_names or ())
        self._elements = list(elements or ())
        self._rebuild()

    def shown(self) -> tuple[ShownQuantity, ...]:
        return shown_quantities(self._selection, self._species, self._elements)

    def actions_by_key(self) -> dict[str, QAction]:
        """The menu's check boxes by `"pme"`, `"ion:<name>"` and `"element:<symbol>"` (for tests)."""
        return {action.data(): action for action in self._menu.actions() if action.isCheckable()}

    def _rebuild(self) -> None:
        self._menu.clear()
        pme = self._menu.addAction(PME_TEXT)
        pme.setCheckable(True)
        pme.setChecked(bool(self._selection[PME_KEY]))
        pme.setData(PME_KEY)
        pme.setToolTip("The fraction of the ions of a bin that come from multiple events.")
        pme.toggled.connect(self._on_toggled)
        self._menu.addSection("Ions: concentration among the ranged ions")
        self._add_choices([(name, display_species_name(name)) for name in self._species], "ion", IONS_KEY)
        self._menu.addSection("Elements: atomic composition, decomposed")
        self._add_choices([(element, element) for element in self._elements], "element", ELEMENTS_KEY)
        self._update_text()

    def _update_text(self) -> None:
        labels = [q.label if q.kind != PME else PME_TEXT for q in self.shown()]
        if not labels:
            text = NOTHING_TEXT
        elif len(labels) <= MAX_NAMED:
            text = ", ".join(labels)
        else:
            text = f"{', '.join(labels[:2])}, … ({len(labels)} quantities)"
        self.setText(text)
        self.setToolTip(
            "What the proxigram shows over the distance, any number at once: the local PME (upper plot), "
            "and in the lower plot, in at.%, the concentration of ranged ions among all ranged ions and "
            "the atomic composition of elements, the ions decomposed into their atoms as in the "
            "Composition tab. Independent of \"Field\". Chosen now: " + ("; ".join(labels) if labels else "nothing")
        )

    def _add_choices(self, choices, prefix: str, key: str) -> None:
        if not choices:
            none = self._menu.addAction("(none: no range file)" if not self._species else "(none)")
            none.setEnabled(False)
            return
        chosen = set(self._selection[key])
        for name, text in choices:
            action = self._menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(name in chosen)
            action.setData(f"{prefix}:{name}")
            action.toggled.connect(self._on_toggled)

    def _on_toggled(self, checked: bool) -> None:
        action = self.sender()
        if not isinstance(action, QAction):
            return
        key = action.data()
        value = self.selection()
        if key == PME_KEY:
            value[PME_KEY] = checked
        else:
            prefix, name = key.split(":", 1)
            names = value[IONS_KEY if prefix == "ion" else ELEMENTS_KEY]
            if checked and name not in names:
                names.append(name)
            elif not checked and name in names:
                names.remove(name)
        if value == self._selection:
            return
        self._selection = value
        self._update_text()  # the menu stays as it is: it may be open
        self.changed.emit()
