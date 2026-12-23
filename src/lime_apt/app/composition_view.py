"""Composition view: PMI, mean fragment size, and species distribution for one dataset.

Runs `lime_apt.io.rrng.assign_species` and the
`lime_apt.analysis.composition` functions (`molecular_ion_fraction`,
`mean_fragment_size`, `species_distribution`, `atomic_composition`) on a
`QThread` (see "Code conventions" in CONTRIBUTING.md); this module only calls
those functions and displays their result, no analysis logic of its own.

Species assignment needs a range file to work from; without one there is
nothing to compute here (unlike `multiplicity_view`, which still has a
meaningful "all ions" result without ranges). If `dataset.ranges` is
`None`, `set_dataset` shows only an explanatory hint and no stats or table
— it does not start a worker. There is nothing for the user to adjust
(no bin width, no mode) — the result is a fixed summary of the dataset's
own composition, so this view has no controls and never recomputes after
the one-shot load in `set_dataset`.

`CompositionResult` bundles the three analysis results purely for the
worker's `finished_result` signal; it carries no logic of its own.

Species assignment uses `dataset.effective_ranges`, not `dataset.ranges` —
a species deselected in `species_selector_view.SpeciesSelectorView` is
excluded exactly as if its ranges were removed from the file
(`refresh_species_selection`, called by `main_window.py` when the
selection changes). A deselected species' ions simply become unranged;
that can drive PMI, mean fragment size, and the table to `n/a`/all-zero if
every species ends up deselected, the same as a range file with only
unranged ions would.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QPalette
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lime_apt.analysis.composition import (
    AtomicComposition,
    MeanFragmentSize,
    MolecularIonFraction,
    SpeciesDistribution,
    atomic_composition,
    mean_fragment_size,
    molecular_ion_fraction,
    species_distribution,
)
from lime_apt.app._busy import BusyThread
from lime_apt.app._compute_when_shown import ComputeWhenShownMixin
from lime_apt.app._error_common import ErrorBanner
from lime_apt.app._explanation_common import CollapsibleExplanation
from lime_apt.app._layout_metrics import PanelBackground, page_layout, set_padding
from lime_apt.app._shown_result import result_cleared, result_shown
from lime_apt.app._table_copy import install_table_copy
from lime_apt.core.ion_names import species_name as display_species_name
from lime_apt.core.number_format import format_number
from lime_apt.io.rrng import RrngData, assign_species


@dataclass
class CompositionResult:
    pmi: MolecularIonFraction
    fragment: MeanFragmentSize
    distribution: SpeciesDistribution
    atoms: AtomicComposition


class CompositionWorker(BusyThread):
    """Assigns species and computes all three composition results off the GUI thread."""

    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(self, m_n: np.ndarray, event: np.ndarray, ranges: RrngData, parent=None) -> None:
        super().__init__(parent)
        self._m_n = m_n
        self._event = event
        self._ranges = ranges

    def run(self) -> None:
        try:
            species_index = assign_species(self._m_n, self._ranges, on_overlap="mark")
            pmi = molecular_ion_fraction(species_index, self._ranges.n_atoms, event=self._event)
            fragment = mean_fragment_size(species_index, self._ranges.n_atoms, event=self._event)
            distribution = species_distribution(species_index, len(self._ranges.species_names))
            atoms = atomic_composition(
                species_index, self._ranges.species_composition, event=self._event
            )
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        self.finished_result.emit(CompositionResult(pmi, fragment, distribution, atoms))


class CompositionView(ComputeWhenShownMixin, QWidget):
    """Composition summary for one dataset: PMI, mean fragment size, species distribution table."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._dataset = None
        self._worker: CompositionWorker | None = None

        self._no_ranges_label = QLabel(
            "No range file loaded. Composition analysis (PMI, mean fragment size, species "
            "distribution) assigns ions to species from a range file — load one to see it."
        )
        self._no_ranges_label.setWordWrap(True)
        self._no_ranges_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._explanation_label = CollapsibleExplanation(
            "Composition of the ranged ions: PMI, fragment size, species and element shares.",
            "Element shares are counted in atoms rather than ions, so a polyatomic ion "
            "contributes each of its atoms.\n\n"
            "All uncertainties are calculated over events, not ions or atoms: the ions of one "
            "event are not independent, and neither are the atoms of one polyatomic ion. Each "
            "value is a ratio of sums over events, and its error that of a ratio estimator "
            "over events (user guide: appendix A, \"Statistics: errors over events\")."
        )
        self._explanation_label.set_code_reference("Composition")

        self._error_banner = ErrorBanner()

        highlight_font = QFont()
        highlight_font.setPointSize(highlight_font.pointSize() + 4)
        highlight_font.setBold(True)

        self._pmi_label = QLabel()
        self._pmi_label.setWordWrap(True)
        self._pmi_label.setFont(highlight_font)
        self._pmi_label.setToolTip(
            "PMI, the fraction of ranged ions that are molecular. Its error is the statistical "
            "error over events (each event contributes its ranged ions), since the ions of one "
            "event are not independent."
        )

        self._fragment_label = QLabel()
        self._fragment_label.setWordWrap(True)
        self._fragment_label.setFont(highlight_font)
        self._fragment_label.setToolTip(
            "Mean number of atoms per ranged ion. Its error is the statistical error over "
            "events (atoms and ions summed per event), since the ions of one event are not "
            "independent."
        )

        self._highlight_frame = QFrame()
        self._highlight_frame.setFrameShape(QFrame.Shape.StyledPanel)
        # Painted (`PanelBackground`): the frame and each line on it, as the style sheet painted them
        # before (it reached the labels too, a QLabel being a QFrame; a label's alternate base is darker).
        # The style sheet keeps the style's frame from being drawn, which would also take 1-2 px of room.
        self._highlight_frame.setStyleSheet("QFrame { border: none; }")
        self._highlight_backgrounds = [
            PanelBackground(widget, QPalette.ColorRole.AlternateBase) for widget in (self._highlight_frame, self._pmi_label, self._fragment_label)
        ]
        highlight_layout = QVBoxLayout(self._highlight_frame)
        set_padding(highlight_layout)
        highlight_layout.addWidget(self._pmi_label)
        highlight_layout.addWidget(self._fragment_label)

        self._unassigned_label = QLabel()
        self._unassigned_label.setWordWrap(True)
        self._unassigned_label.setToolTip(
            "Overlapping-range ions have a mass that falls within the range of more than one "
            "species, because those species' ranges overlap in the range file. Excluded from "
            "both the numerator and the denominator of every fraction above, not just this "
            "count."
        )

        self._element_table = QTableWidget()
        install_table_copy(self._element_table)  # Ctrl+C / Copy: the selected cells as text (issue #118)
        self._element_table.setColumnCount(3)
        self._element_table.setHorizontalHeaderLabels(["Element", "Atom count", "Atom %"])
        self._element_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._element_table.verticalHeader().setVisible(False)
        self._element_table.setToolTip(
            "Atom % per element with its statistical error over events (atoms summed per "
            "event): this accounts both for the correlation between the ions of one event and "
            "for the atoms of one polyatomic ion arriving together."
        )

        self._table = QTableWidget()
        install_table_copy(self._table)  # Ctrl+C / Copy: the selected cells as text (issue #118)
        self._table.setColumnCount(4)
        self._table.setHorizontalHeaderLabels(["Species", "Atoms", "Ion count", "Fraction"])
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)

        self._content = QWidget()
        content_layout = QVBoxLayout(self._content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.addWidget(self._error_banner)
        content_layout.addWidget(self._highlight_frame)
        content_layout.addWidget(self._unassigned_label)
        content_layout.addWidget(self._explanation_label)
        content_layout.addWidget(self._element_table)
        content_layout.addWidget(self._table)

        layout = page_layout(self)
        layout.addWidget(self._no_ranges_label)
        layout.addWidget(self._content)

    def set_dataset(self, dataset) -> None:
        self._dataset = dataset
        self._clear_result()
        has_ranges = dataset.ranges is not None
        self._no_ranges_label.setVisible(not has_ranges)
        self._content.setVisible(has_ranges)
        if not has_ranges:
            return
        self._recompute()

    def _clear_result(self) -> None:
        """Remove the result on display, figures and tables (and with them what Copy gives):
        nothing of another dataset, and nothing older under the banner of a failed computation
        (issue #137, `_shown_result`)."""
        result_cleared(self)
        for label in (self._pmi_label, self._fragment_label, self._unassigned_label):
            label.setText("")
        self._element_table.setRowCount(0)
        self._table.setRowCount(0)

    def _recompute(self) -> None:
        if self._dataset is None or self._dataset.ranges is None:
            return
        if not self._shown_or_deferred("_recompute"):
            return
        if self._worker is not None and self._worker.isRunning():
            return

        self._error_banner.clear()
        self._worker = CompositionWorker(
            self._dataset.epos.m_n, self._dataset.epos.event, self._dataset.effective_ranges, self
        )
        self._worker.finished_result.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def refresh_species_selection(self) -> None:
        """Recompute after a species was (de)selected elsewhere (`species_selector_view.py`).

        `_recompute` already reads `self._dataset.effective_ranges` fresh
        each time, so re-running it is all that's needed.
        """
        self._recompute()

    def _on_result(self, result: CompositionResult) -> None:
        pmi = result.pmi
        fragment = result.fragment
        distribution = result.distribution
        atoms = result.atoms
        ranges = self._dataset.effective_ranges
        result_shown(self)

        self._pmi_label.setText(
            f"PMI (molecular ion fraction): {_format_percent(pmi.fraction)} "
            f"± {_format_percent(pmi.fraction_err)} "
            f"({format_number(pmi.n_molecular, grouped=True)} of {format_number(pmi.n_assigned, grouped=True)} ranged ions)"
        )
        self._fragment_label.setText(
            f"Mean fragment size: {_format_value(fragment.mean)} "
            f"± {_format_value(fragment.mean_err)} atoms/ion"
        )
        self._unassigned_label.setText(
            f"Unranged ions: {format_number(distribution.n_unranged, grouped=True)} ({_format_percent(distribution.n_unranged_fraction)}) "
            f"— Overlapping-range ions: {format_number(distribution.n_ambiguous, grouped=True)} "
            f"({_format_percent(distribution.n_ambiguous_fraction)}), i.e. ions whose mass falls "
            "within the ranges of more than one species"
        )

        element_order = np.argsort(-atoms.atom_fraction)
        self._element_table.setRowCount(len(element_order))
        for row, element in enumerate(element_order):
            self._element_table.setItem(row, 0, QTableWidgetItem(atoms.element_names[element]))
            self._element_table.setItem(
                row, 1, QTableWidgetItem(format_number(int(atoms.atom_counts[element]), grouped=False))
            )
            self._element_table.setItem(
                row,
                2,
                QTableWidgetItem(
                    f"{_format_percent(atoms.atom_fraction[element])} "
                    f"± {_format_percent(atoms.atom_fraction_err[element])}"
                ),
            )
        self._element_table.resizeColumnsToContents()

        order = np.argsort(-distribution.ion_counts)
        self._table.setRowCount(len(order))
        for row, species in enumerate(order):
            self._table.setItem(row, 0, QTableWidgetItem(display_species_name(ranges.species_names[species])))
            self._table.setItem(row, 1, QTableWidgetItem(str(int(ranges.n_atoms[species]))))
            self._table.setItem(row, 2, QTableWidgetItem(format_number(int(distribution.ion_counts[species]), grouped=False)))
            self._table.setItem(row, 3, QTableWidgetItem(_format_percent(distribution.ion_fraction[species])))
        self._table.resizeColumnsToContents()

    def _on_failed(self, message: str) -> None:
        self._clear_result()
        self._error_banner.show_error("Failed to compute composition", message)


def _format_percent(value: float) -> str:
    return f"{value:.2%}" if math.isfinite(value) else "n/a"


def _format_value(value: float) -> str:
    return f"{value:.3f}" if math.isfinite(value) else "n/a"
