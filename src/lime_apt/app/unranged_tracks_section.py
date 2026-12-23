"""Tracks with an unranged fragment in the Saxey view's "Decay channels" (issue #94, stage B).

Below the candidate list of stage A: a button that starts
`lime_apt.analysis.unranged_tracks` (the Hough-type vote over all straight lines of the pair map
in reciprocal coordinates, docs/user_guide.md#saxey-unranged-fragment), the settings of the search -- the elements the
formulas are built from (a check box each; at first those of the range file's molecular ions) and
the m/n range of the pair map -- and the list of its hits.

A hit is a *structure* on the map: a line with significantly more pairs than the event-mixing
control. The formulas listed with it are suggestions -- every two-body channel of the chosen
elements that explains the same pairs --, the first one the most significant. The list has one row
per structure (number B1, B2, ..., apparent parent m/n, mass share, significance, pairs, mirror
test, number of formulas, the first formula) and below it, when opened, one row per formula
(whether its parent and fragments are ions of the range file, the mass spectrum at the parent's
m/n). The tooltip of a structure's formula cell lists all its formulas. The Saxey view draws the
first formula's track of every structure whose mark is on, dashed, with its number.

Search and display only: nothing of this enters the multiplicity view's tile or the sums of
"Decay channels". An exact count (the count of stage A, with side bands) is made on request for
the row selected, one formula at a time, against the known channels and the tracks stage A found;
its result is shown in the row.

The search needs stage A for the same dataset and FWHM/m (its tracks are masked): `UnrangedTrackWorker`
takes it from the result cache, else waits for the search running or runs it first -- through
`Dataset.shared`, so it never runs twice at once -- and hands it to the view, which lists it as if
its own button had been pressed. Neither the elements (they belong to the range file) nor the m/n
range (like the Saxey view's own mass range) is remembered.

This module only displays and starts; `SaxeyView` owns the workers (`main_window.py` finds a
dataset's workers as attributes of its views).
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lime_apt.analysis.dissociation import (
    candidate_track_search,
    estimate_relative_peak_width,
)
from lime_apt.analysis.unranged_tracks import (
    GUMBEL_FPR,
    MAX_ATOMS,
    MIN_PAIRS,
    NULL_SAMPLES,
    SIGNAL_Z,
    Grid,
    PairMaps,
    TrackFormula,
    TrackStructure,
    UnrangedTrackSearch,
    default_elements,
    doubles_mass_range,
    pair_maps,
    range_file_elements,
    ranged_atom_shares,
    search_maps,
    with_mirror_tests,
    with_parent_peaks,
)
from lime_apt.app._busy import CancellableBusyThread
from lime_apt.app._gl_volume_common import wrap_controls_row
from lime_apt.app._number_fields import DoubleSpinBox
from lime_apt.app._result_cache import species_assignment_key
from lime_apt.app._shared_computations import shared_of
from lime_apt.app._table_copy import install_table_copy
from lime_apt.app.decay_channels_panel import (
    CONTROL_MIXES,
    CONTROL_SEED,
    CONTROL_WINDOW,
    mirror_cell,
    peak_cell,
    shared_candidate_search,
)
from lime_apt.core.number_format import format_number
from lime_apt.core.pairs import Cancelled, event_pairs

# The m/n range of the pair map (Da). The study of issue #94 (not published) set it by hand per
# dataset. The app's default is read from the dataset:
# the 0.1 % to 99.9 % quantile of the m/n of the doubles' ions, the upper bound at least 1000 Da
# (`doubles_mass_range`, decided after the measurements of issue #94: a fixed 0.9-1000 Da and the
# upper quantile alone each lost hits on measured datasets). It fixes the
# map's grid, so the threshold and the significances depend on it slightly. This range is shown
# only until the default is read, and kept when a dataset has no double event.
FALLBACK_MASS_RANGE = (0.9, 1000.0)
FEW_ATOMS_TIP = "few atoms in the ranges; adds ambiguity (e.g. Ti2O2 ≈ Te)"
DETERMINING = "Reading the defaults: the m/n range of the doubles' ions and the elements' shares of the ranged atoms…"
ORIGIN = "Saxey view"
THRESHOLD_NOTE = (
    "The threshold depends on the map's grid and so on the m/n range (on the test data by up to abou"
    "t 1 sigma); structures up to about 1 sigma above the threshold can drop out or come in with another range."
    " The significances move with the grid too: structures of several sigma can drop out with another range."
)
BUTTON_TEXT = "Search tracks with an unranged fragment (slow)"
TITLE = "Structures with an unranged fragment – the formulas are suggestions"
SPECIFICITY = (
    "In a dense isotope pattern the count per channel is not specific: channels of nearly the same "
    "apparent parent m/n and mass share take the same pairs. An exact count confirms a structure, "
    "not a formula."
)
_TOOLTIP = (
    "Look for decay tracks of which a fragment is not in the range file, without a list of channels "
    "to start from. In reciprocal coordinates (1/x, 1/y) every decay track is a straight line that "
    "ends on the diagonal at the parent's charge-to-mass ratio; the pairs of double events off the "
    "peak lines vote for every such line, and the same is done with the event-mixing control and "
    f"with {NULL_SAMPLES} further mixes in which nothing is correlated.\n\n"
    "Rated are channels, not single lines: every two-body split of an ion of the elements checked "
    f"(up to {MAX_ATOMS} atoms, parent 2+ or 3+) with at least one fragment that is not an ion of the "
    "range file, its isotopologue tracks weighted with their abundance. A hit needs the largest of "
    f"{SIGNAL_Z:g} sigma, the largest value any channel reaches in the mixes, and the "
    f"{GUMBEL_FPR * 100:g} % quantile of a Gumbel distribution fitted to those maxima, and at least "
    f"{MIN_PAIRS:g} estimated pairs. {THRESHOLD_NOTE} Masked: the peak lines of the ranges and of peaks without a "
    "range, the zones around their crossings, a band at the diagonal, and the tracks already known "
    "(the range file's channels and those the search for tracks with a parent not in the range file "
    "found -- that search runs first if it has not).\n\n"
    "A hit is a structure on the map. The strongest channel is taken, its pairs are removed, and the "
    "channels that lose their signal with it are listed as its other formulas: they explain the same "
    f"pairs. The formulas are suggestions. {SPECIFICITY}\n\n"
    "The estimated pairs are those on the lines' windows in the map, not a corrected number of "
    "decays, and nothing of this enters the tile \"PME without in-flight dissociation\" or the sums "
    "of \"Decay channels\". Slow: minutes for some ten million ions; more elements mean many more "
    "channels."
)
_SHOW_TIP = (
    "Draw the track of this structure's first formula, dashed, with its number B1, B2, ... After a "
    "search every structure listed is on: only hits above the threshold are listed. Open a row for "
    "its formulas."
)
_MIRROR_TIP = (
    "A hint, not a criterion: the mirror test of the first formula's track, counted as in the "
    "candidate list above (excess pairs near the exact track minus the excess near its mirror "
    "image). \"too short\": the track is shorter than 12 F."
)
_EXACT_TIP = (
    "On request (\"Count selected exactly\", or the context menu): the formula's track counted as "
    "the candidates above are -- band, side bands, acceptance --, against the known channels and the "
    "tracks found above, this formula alone. Other formulas of the same structure are not counted "
    "with it, so they do not compete for its pairs; counted together the numbers can be smaller. "
    "Each count is a pass of its own over the doubles and their control: seconds on a few million "
    "ions, but it can take several minutes per formula on large datasets. "
    + SPECIFICITY
)
_COLUMNS = [
    ("Structure", _SHOW_TIP),
    ("Apparent parent m/n", "Where the line ends on the diagonal: 1/p in Da, from the first formula. \"Apparent\": it is a property of the line; which ion it belongs to is a suggestion."),
    ("μ", "Mass share of the fragment of lower m/q in the parent, m_a / M: the line's slope."),
    ("Significance", "Li-Ma significance of the channel against the control when it was accepted (after the pairs of the hits before it were removed); for a formula row: before any hit was removed."),
    ("Pairs", "Estimated pairs on the channel's lines (real minus scaled control, abundance-weighted), as in the significance column. Not a corrected number of decays."),
    ("Mirror test", _MIRROR_TIP),
    ("Formulas", "How many channels explain this structure: the first one and those that lost their signal when its pairs were removed."),
    ("Suggested formula", "The most significant channel that explains the structure; a suggestion. The tooltip lists all of them, most significant first; open the row to see each with its values."),
    ("In range file", "Whether the formula's parent and its two fragments are ions of the range file."),
    ("Peak at parent m/n", "Ions in the mass spectrum where the formula's parent would land undissociated, against the local background (as in the candidate list above)."),
    ("Exact count", _EXACT_TIP),
]
(COL_SHOW, COL_PARENT, COL_MU, COL_Z, COL_PAIRS, COL_MIRROR, COL_COUNT, COL_FORMULA, COL_RANGED, COL_PEAK, COL_EXACT) = range(11)
_ROLE_HIT = Qt.ItemDataRole.UserRole  # (structure number, formula index or None)


def unranged_key(dataset, rel_fwhm: float, elements, mass_range) -> tuple:
    """The result cache key of a search: FWHM/m, species assignment, elements and m/n range."""
    return (
        "unranged_tracks", float(rel_fwhm), species_assignment_key(dataset.effective_ranges), tuple(sorted(elements)),
        (float(mass_range[0]), float(mass_range[1])),
    )  # fmt: skip


def maps_key(dataset, rel_fwhm: float, mass_range) -> tuple:
    """The cache key of the pair maps: they depend on FWHM/m, the m/n range and the range file."""
    return ("unranged_maps", float(rel_fwhm), (float(mass_range[0]), float(mass_range[1])))


def exact_key(dataset, rel_fwhm: float, channel) -> tuple:
    return ("unranged_exact", float(rel_fwhm), species_assignment_key(dataset.effective_ranges), channel.label)


class UnrangedTrackWorker(CancellableBusyThread):
    """Stage B: FWHM/m (estimated if none is given), stage A (`stage_a`, else the shared search:
    waited for or run first; announced with `stage_a_ready` as `(rel_fwhm, search)`), the pair maps
    (`maps`, else built and announced with `maps_ready` as `(key, maps)`), the search, the mirror
    tests and the parent peaks. Emits `finished_result` with `(key, search)`; `progress` with the
    phase for the status line."""

    progress = Signal(str)
    stage_a_ready = Signal(object)
    maps_ready = Signal(object)
    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(self, dataset, pairs, known, rel_fwhm, elements, mass_range, stage_a=None, maps=None, parent=None) -> None:
        super().__init__(parent)
        self._dataset = dataset
        self._pairs = pairs
        self._known = tuple(known)
        self._rel_fwhm = rel_fwhm
        self._elements = tuple(sorted(elements))
        self._mass_range = (float(mass_range[0]), float(mass_range[1]))
        self._stage_a = stage_a
        self._maps: PairMaps | None = maps

    def _waiting_for_stage_a(self, origin: str) -> None:
        self.progress.emit(f"Waiting for the search for tracks with a parent not in the range file running in the {origin}…")

    def run(self) -> None:
        dataset = self._dataset
        epos = dataset.epos
        try:
            rel_fwhm = self._rel_fwhm
            if rel_fwhm is None:
                rel_fwhm = estimate_relative_peak_width(epos.m_n, dataset.ranges).value
            if rel_fwhm is None:
                raise ValueError("No single-isotope peak to estimate FWHM/m from: enter it.")
            grid = Grid.of(*self._mass_range, rel_fwhm)
            stage_a = self._stage_a
            if stage_a is None:
                self.progress.emit("First the tracks with a parent not in the range file (they are masked)…")
                stage_a = shared_candidate_search(
                    dataset, self._pairs, self._known, rel_fwhm, ORIGIN, self.cancel_event, self._waiting_for_stage_a
                )
                self.stage_a_ready.emit((float(rel_fwhm), stage_a))
            mask = self._known + tuple(c.channel for c in stage_a.found)
            given = self._maps

            def compute(stop, progress):
                i, j = self._pairs if self._pairs is not None else event_pairs(epos.mult, epos.event)
                maps = given
                if maps is None:
                    progress(f"Pair maps: the doubles, their control and {NULL_SAMPLES} null samples…")
                    maps = pair_maps(
                        epos.m_n, epos.event, epos.mult, i, j, dataset.ranges, grid,
                        window=CONTROL_WINDOW, mixes=CONTROL_MIXES, seed=CONTROL_SEED, cancel=stop,
                    )  # fmt: skip
                progress("Searching: every channel on the null samples, then the hits one after the other…")
                search = search_maps(
                    maps, dataset.ranges, mask, self._elements, formula_ranges=dataset.effective_ranges, cancel=stop
                )
                if search.hits:
                    progress("Mirror test and mass spectrum of the hits…")
                    search = with_mirror_tests(
                        search, epos.m_n, epos.event, epos.mult, i, j, dataset.ranges,
                        window=CONTROL_WINDOW, mixes=CONTROL_MIXES, seed=CONTROL_SEED, cancel=stop,
                    )  # fmt: skip
                    search = with_parent_peaks(search, epos.m_n, dataset.ranges)
                return maps, search

            key = unranged_key(dataset, rel_fwhm, self._elements, self._mass_range)
            handle = shared_of(dataset).join(key, ORIGIN, compute)
            maps, search = handle.wait(self.cancel_event, self.progress.emit)
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if self.cancel_event.is_set():
            self.cancelled.emit()
            return
        if given is None:
            self.maps_ready.emit((maps_key(dataset, rel_fwhm, self._mass_range), maps))
        self.finished_result.emit((key, search))


class UnrangedDefaultsWorker(CancellableBusyThread):
    """The defaults of a dataset: the m/n range of its doubles' ions (`doubles_mass_range`; None
    without a double event) and each element's share of the ranged atoms (`ranged_atom_shares`, all
    ranges of the range file). Emits `finished_result` with `(mass_range, shares)`."""

    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(self, dataset, parent=None) -> None:
        super().__init__(parent)
        self._dataset = dataset

    def run(self) -> None:
        epos = self._dataset.epos
        try:
            try:
                mass_range = doubles_mass_range(epos.m_n, epos.mult, cancel=self.cancel_event)
            except ValueError:
                mass_range = None
            shares = ranged_atom_shares(epos.m_n, self._dataset.ranges, cancel=self.cancel_event)
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if self.cancel_event.is_set():
            self.cancelled.emit()
            return
        self.finished_result.emit((mass_range, shares))


def defaults_key() -> tuple:
    """The cache key of a dataset's defaults (they depend on its ions and its range file only)."""
    return ("unranged_defaults",)


class ExactCountWorker(CancellableBusyThread):
    """The exact count of one formula on request: `candidate_track_search` with this channel as the
    only candidate, the known channels and the tracks stage A found competing. Emits
    `(key, structure number, formula index, CandidateTrack or None)` -- None when the channel stays
    below the screening of that search and is not counted."""

    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(self, dataset, pairs, competing, channel, rel_fwhm, key, where, parent=None) -> None:
        super().__init__(parent)
        self._dataset = dataset
        self._pairs = pairs
        self._competing = tuple(competing)
        self._channel = channel
        self._rel_fwhm = float(rel_fwhm)
        self._key = key
        self.where = where  # (structure number, formula index)

    def run(self) -> None:
        dataset = self._dataset
        epos = dataset.epos

        def compute(stop, _progress):
            i, j = self._pairs if self._pairs is not None else event_pairs(epos.mult, epos.event)
            search = candidate_track_search(
                epos.m_n, epos.event, epos.mult, i, j, self._competing, (self._channel,), dataset.ranges, self._rel_fwhm,
                window=CONTROL_WINDOW, mixes=CONTROL_MIXES, seed=CONTROL_SEED, cancel=stop,
            )  # fmt: skip
            return search.candidates[0] if search.candidates else None

        try:
            counted = shared_of(dataset).join(self._key, ORIGIN, compute).wait(self.cancel_event)
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if self.cancel_event.is_set():
            self.cancelled.emit()
            return
        self.finished_result.emit((self._key, *self.where, counted))


NOT_COUNTED = "below the screening (3σ), not counted"


def exact_cell(counted) -> tuple[str, str]:
    """(text, tooltip) of the cell "Exact count" for a counted formula (`ExactCountWorker`)."""
    if counted is None:
        return NOT_COUNTED, (
            "With its dominant isotopologue tracks alone the formula's track stays below 3 sigma against "
            "the known channels and the tracks found above; it is then not counted exactly."
        )
    track = counted.excess.track
    mirror_text, _ = mirror_cell(counted.mirror)
    text = f"{track.value:+.0f} ± {track.error:.0f} ({track.z:+.1f}σ), {counted.excess.rating}"
    tip = (
        f"Corrected excess along this formula's track, doubles: {track.value:+.1f} ± {track.error:.1f} pairs "
        f"({track.z:+.2f}σ, error over events), {counted.excess.bins_used} of {counted.excess.net.size} steps "
        f"evaluated, rated {counted.excess.rating}. Mirror test: {mirror_text or 'none'}. Counted alone against "
        f"the known channels and the tracks found above. {SPECIFICITY}"
    )
    return text, tip


def _yes_no(flag: bool) -> str:
    return "yes" if flag else "no"


def ranged_text(formula: TrackFormula) -> str:
    ch = formula.channel
    return (
        f"parent {ch.parent.label}: {_yes_no(formula.parent_ranged)}; {ch.fragment_a.label}: {_yes_no(formula.a_ranged)}; "
        f"{ch.fragment_b.label}: {_yes_no(formula.b_ranged)}"
    )


def formulas_tip(hit: TrackStructure) -> str:
    """Every formula of a structure, one per line, for the tooltip of its formula cell."""
    lines = [f"Structure B{hit.number}: {len(hit.formulas)} formula{'s' if len(hit.formulas) != 1 else ''} explain it. Suggestions, most significant first:"]
    for k, f in enumerate(hit.formulas, start=1):
        peak_text, _ = peak_cell(f.parent_peak)
        lines.append(
            f"{k}. {f.channel.equation}  ({f.z_first:.1f}σ, {f.pairs_first:.0f} pairs before any hit was removed). "
            f"In range file: {ranged_text(f)}. Peak at parent m/n {f.channel.parent.mass_to_charge:.2f} Da: {peak_text or 'not counted'}."
        )
    lines.append(SPECIFICITY)
    return "\n".join(lines)


class UnrangedTracksSection(QWidget):
    """The controls and the hit list of stage B (module docstring)."""

    search_requested = Signal()
    shown_changed = Signal()
    structure_selected = Signal(object)  # structure number or None
    exact_count_requested = Signal(int, int)  # structure number, formula index

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._search: UnrangedTrackSearch | None = None
        self._exact: dict[tuple[int, int], tuple[str, str]] = {}
        self._element_boxes: dict[str, QCheckBox] = {}
        self._defaults_ready = False
        self._syncing = False

        self._button = QPushButton(BUTTON_TEXT, self)
        self._button.setToolTip(_TOOLTIP)
        self._button.clicked.connect(self.search_requested)
        self._show_checkbox = QCheckBox("Show structure tracks", self)
        self._show_checkbox.setToolTip(
            "Draw the first formula's track of every structure listed, dashed and numbered B1, B2, ...: "
            "structures, their formulas are suggestions. Switches all on or off; each structure has its own mark."
        )
        self._show_checkbox.setEnabled(False)
        self._show_checkbox.toggled.connect(self._on_all_toggled)
        self._lower_spin = DoubleSpinBox(self)
        self._upper_spin = DoubleSpinBox(self)
        for spin, value in zip((self._lower_spin, self._upper_spin), FALLBACK_MASS_RANGE, strict=True):
            spin.setDecimals(1)
            spin.setRange(0.1, 10000.0)
            spin.setSuffix(" Da")
            spin.setValue(value)
            spin.setToolTip(
                "m/n range of the pair map the search runs on. Both ions of a pair must lie in it, and so must "
                "a formula's apparent parent m/n. It fixes the map's grid (cells of a quarter of FWHM/m in "
                "ln m/n), so the threshold and the significances change slightly with it; a narrower range is "
                "faster. Default: from the 0.1 % to the 99.9 % quantile of the m/n of the ions of double events, "
                "rounded outward to 0.1 Da, the upper bound at least 1000 Da (a heavy parent's fragment lies "
                "beyond the quantile); read again for every dataset. Not remembered."
            )
        self._elements_label = QLabel("Elements:", self)
        self._elements_label.setToolTip(
            "The elements the formulas are built from. Checked at first: those that make up at least 1 % of "
            "the ranged atoms (every ion in a range of the range file counted with the atoms of its species); "
            "every element of the range file can be added. Each further element multiplies the number of "
            "channels (two elements: about a thousand, five: some hundred thousand) and with it the run time. "
            "They belong to the range file and are not remembered."
        )
        # A row of its own that is filled per dataset (`set_ranges`): a plain layout in a widget,
        # the boxes before the stretch at its end.
        self._elements_box = QWidget(self)
        self._elements_row = QHBoxLayout(self._elements_box)
        self._elements_row.setContentsMargins(0, 0, 0, 0)
        self._elements_row.addWidget(self._elements_label)
        self._elements_row.addStretch(1)
        self._exact_button = QPushButton("Count selected exactly", self)
        self._exact_button.setToolTip(_EXACT_TIP)
        self._exact_button.setEnabled(False)
        self._exact_button.clicked.connect(self._request_exact)
        self._status = QLabel(self)
        self._status.setWordWrap(True)
        self._title = QLabel(TITLE, self)
        self._title.setToolTip(_TOOLTIP)
        self._title.setVisible(False)

        row = QHBoxLayout()
        row.addWidget(self._button)
        row.addWidget(self._show_checkbox)
        row.addWidget(QLabel("m/n from:", self))
        row.addWidget(self._lower_spin)
        row.addWidget(QLabel("to:", self))
        row.addWidget(self._upper_spin)
        row.addWidget(self._exact_button)

        self._tree = QTreeWidget(self)
        self._tree.setColumnCount(len(_COLUMNS))
        header = QTreeWidgetItem([name for name, _ in _COLUMNS])
        for k, (_, tip) in enumerate(_COLUMNS):
            header.setToolTip(k, tip)
        self._tree.setHeaderItem(header)
        self._tree.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._tree.setRootIsDecorated(True)
        self._tree.setUniformRowHeights(True)
        self._tree.setToolTip(f"{TITLE}. {THRESHOLD_NOTE}")
        self._tree.setMinimumHeight(170)  # a handful of rows, also in a short window (the section scrolls)
        self._tree.itemChanged.connect(self._on_item_changed)
        self._tree.itemSelectionChanged.connect(self._on_selection)
        self._tree.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
        self._exact_action = QAction("Count this formula exactly", self._tree)
        self._exact_action.setToolTip(_EXACT_TIP)
        self._exact_action.triggered.connect(self._request_exact)
        self._tree.addAction(self._exact_action)
        install_table_copy(self._tree)  # Ctrl+C / Copy: the selected cells as text (issue #118), after the tree's own entry
        self._tree.setVisible(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(wrap_controls_row(row))
        layout.addWidget(self._elements_box)
        layout.addWidget(self._status)
        layout.addWidget(self._title)
        layout.addWidget(self._tree, 1)

    # --- settings ------------------------------------------------------------------------------

    def set_ranges(self, ranges) -> None:
        """The element check boxes of `ranges` (None: none), none checked and all held, like the
        m/n fields and the button, until `set_defaults`."""
        for box in self._element_boxes.values():
            self._elements_row.removeWidget(box)
            box.hide()  # stays this widget's child until Qt deletes it: never a window of its own
            box.deleteLater()
        self._element_boxes = {}
        if ranges is not None:
            for element in range_file_elements(ranges):
                box = QCheckBox(element, self._elements_box)
                box.setToolTip(self._elements_label.toolTip())
                self._elements_row.insertWidget(self._elements_row.count() - 1, box)
                self._element_boxes[element] = box
        self._set_defaults_ready(False)

    def _set_defaults_ready(self, ready: bool) -> None:
        self._defaults_ready = ready
        for widget in (self._lower_spin, self._upper_spin, *self._element_boxes.values()):
            widget.setEnabled(ready)
        self._button.setEnabled(ready and bool(self._element_boxes))

    def show_determining(self) -> None:
        """The defaults are being read: fields, boxes and button held."""
        self._set_defaults_ready(False)
        self._status.setText(DETERMINING)

    def set_defaults(self, mass_range: tuple[float, float] | None, shares: dict[str, float]) -> None:
        """Check the elements that make up at least 1 % of the ranged atoms (`shares`, element ->
        share); the others stay unchecked with a tooltip saying why. `mass_range`: the default m/n
        range, None to leave the fields as they are (a new species selection, same dataset)."""
        if mass_range is not None:
            self.set_mass_range(*mass_range)
        checked = set(default_elements(shares, tuple(self._element_boxes)))
        for element, box in self._element_boxes.items():
            box.setChecked(element in checked)
            share = f"{element}: {100 * shares.get(element, 0.0):.3g} % of the ranged atoms."
            if element in checked:
                box.setToolTip(f"{self._elements_label.toolTip()}\n{share}")
            else:
                box.setToolTip(f"{FEW_ATOMS_TIP}\n{share}")
        self._set_defaults_ready(True)
        if self._status.text() == DETERMINING:
            self._status.setText("")

    def defaults_ready(self) -> bool:
        return self._defaults_ready

    def elements(self) -> tuple[str, ...]:
        return tuple(sorted(e for e, box in self._element_boxes.items() if box.isChecked()))

    def set_elements(self, elements) -> None:
        for element, box in self._element_boxes.items():
            box.setChecked(element in elements)

    def element_choices(self) -> tuple[str, ...]:
        return tuple(sorted(self._element_boxes))

    def mass_range(self) -> tuple[float, float]:
        return (self._lower_spin.value(), self._upper_spin.value())

    def set_mass_range(self, lower: float, upper: float) -> None:
        self._lower_spin.setValue(lower)
        self._upper_spin.setValue(upper)

    # --- state ---------------------------------------------------------------------------------

    def search(self) -> UnrangedTrackSearch | None:
        return self._search

    def status_text(self) -> str:
        return self._status.text()

    def show_running(self, text: str) -> None:
        self._button.setEnabled(False)
        self._status.setText(text)

    def show_idle(self, text: str | None = None) -> None:
        self._button.setEnabled(self._defaults_ready and bool(self._element_boxes))
        if text is not None:
            self._status.setText(text)

    def clear(self) -> None:
        self._search = None
        self._exact = {}
        self._syncing = True
        try:
            self._tree.clear()
            self._show_checkbox.setChecked(False)
        finally:
            self._syncing = False
        self._tree.setVisible(False)
        self._title.setVisible(False)
        self._show_checkbox.setEnabled(False)
        self._exact_button.setEnabled(False)
        self.show_idle("")

    def show_search(self, search: UnrangedTrackSearch, exact: dict | None = None) -> None:
        """List the hits of `search`, every mark on; `exact`: (structure number, formula index) ->
        counted formula, for the counts already made."""
        self._search = search
        self._exact = {}
        self._syncing = True
        try:
            self._tree.clear()
            for hit in search.hits:
                self._tree.addTopLevelItem(self._hit_item(hit))
            self._show_checkbox.setChecked(bool(search.hits))
        finally:
            self._syncing = False
        for where, counted in (exact or {}).items():
            self.set_exact(*where, counted)
        for c in range(self._tree.columnCount()):
            self._tree.resizeColumnToContents(c)
            if self._tree.columnWidth(c) > 320:
                self._tree.setColumnWidth(c, 320)
        # room for a formula row's number (B1.1), which is indented below its structure
        self._tree.setColumnWidth(COL_SHOW, self._tree.columnWidth(COL_SHOW) + 2 * self._tree.indentation())
        self._tree.setVisible(bool(search.hits))
        self._title.setVisible(bool(search.hits))
        self._show_checkbox.setEnabled(bool(search.hits))
        gumbel = f"{search.gumbel_threshold:.2f}σ" if search.gumbel_threshold == search.gumbel_threshold else "none"
        n = len(search.hits)
        self.show_idle(
            f"{n} structure{'s' if n != 1 else ''} above the threshold of {search.threshold:.2f}σ (largest of {SIGNAL_Z:g}σ, "
            f"the null samples' maximum {search.null_max_largest:.2f}σ and their Gumbel {GUMBEL_FPR * 100:g} % quantile {gumbel}); "
            f"{format_number(search.n_channels, grouped=True)} channels of {', '.join(search.elements)}, {format_number(search.n_rated, grouped=True)} rated; "
            f"{format_number(search.pairs_searched, grouped=True)} of {format_number(search.n_doubles, grouped=True)} pairs of doubles searched "
            f"({search.mass_range[0]:g}–{search.mass_range[1]:.0f} Da, FWHM/m {search.rel_fwhm:.2e}; "
            f"{search.n_masked_channels} known tracks and {len(search.unranged_peaks)} peaks without a range masked). "
            "Structures; their formulas are suggestions."
        )

    def _hit_item(self, hit: TrackStructure) -> QTreeWidgetItem:
        first = hit.formulas[0]
        mirror_text, mirror_tip = mirror_cell(hit.mirror)
        peak_text, peak_tip = peak_cell(first.parent_peak)
        tip = formulas_tip(hit)
        cells = {
            COL_SHOW: (f"B{hit.number}", _SHOW_TIP),
            COL_PARENT: (f"{hit.parent_mn:.2f}", f"1/p = {hit.parent_mn:.4f} Da (first formula)"),
            COL_MU: (f"{hit.mu:.3f}", f"μ = {hit.mu:.5f} (first formula)"),
            COL_Z: (f"{hit.z:.1f}σ", f"{hit.z:.3f}σ when accepted; {first.z_first:.3f}σ before any hit was removed"),
            COL_PAIRS: (f"{hit.pairs:.0f}", f"{hit.pairs:.1f} estimated pairs against {hit.expected:.1f} expected from the control on the channel's lines"),
            COL_MIRROR: (mirror_text or "too short", mirror_tip or _MIRROR_TIP),
            COL_COUNT: (str(len(hit.formulas)), tip),
            COL_FORMULA: (first.channel.equation, tip),
            COL_RANGED: (ranged_text(first), tip),
            COL_PEAK: (peak_text, peak_tip),
            COL_EXACT: ("", _EXACT_TIP),
        }
        item = QTreeWidgetItem()
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(COL_SHOW, Qt.CheckState.Checked)
        item.setData(COL_SHOW, _ROLE_HIT, (hit.number, None))
        for column, (text, cell_tip) in cells.items():
            item.setText(column, text)
            item.setToolTip(column, cell_tip)
        for k, formula in enumerate(hit.formulas):
            item.addChild(self._formula_item(hit, k, formula))
        return item

    def _formula_item(self, hit: TrackStructure, k: int, formula: TrackFormula) -> QTreeWidgetItem:
        ch = formula.channel
        peak_text, peak_tip = peak_cell(formula.parent_peak)
        mu = ch.fragment_a.mass / ch.parent.mass
        cells = {
            COL_SHOW: (f"B{hit.number}.{k + 1}", f"Formula {k + 1} of structure B{hit.number}: a suggestion."),
            COL_PARENT: (f"{ch.parent.mass_to_charge:.2f}", f"{ch.parent.mass_to_charge:.4f} Da"),
            COL_MU: (f"{mu:.3f}", f"μ = {mu:.5f}"),
            COL_Z: (f"{formula.z_first:.1f}σ", f"{formula.z_first:.3f}σ before any hit was removed"),
            COL_PAIRS: (f"{formula.pairs_first:.0f}", f"{formula.pairs_first:.1f} estimated pairs before any hit was removed"),
            COL_FORMULA: (ch.equation, f"{ch.equation}: a suggestion. {SPECIFICITY}"),
            COL_RANGED: (ranged_text(formula), ranged_text(formula)),
            COL_PEAK: (peak_text, peak_tip),
            COL_EXACT: ("", _EXACT_TIP),
        }
        item = QTreeWidgetItem()
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
        item.setData(COL_SHOW, _ROLE_HIT, (hit.number, k))
        for column, (text, cell_tip) in cells.items():
            item.setText(column, text)
            item.setToolTip(column, cell_tip)
        return item

    # --- the marks -----------------------------------------------------------------------------

    def shown_structures(self) -> set[int]:
        """Numbers of the structures whose mark is on."""
        items = (self._tree.topLevelItem(r) for r in range(self._tree.topLevelItemCount()))
        return {item.data(COL_SHOW, _ROLE_HIT)[0] for item in items if item.checkState(COL_SHOW) == Qt.CheckState.Checked}

    def set_structure_shown(self, number: int, shown: bool) -> None:
        self._item(number).setCheckState(COL_SHOW, Qt.CheckState.Checked if shown else Qt.CheckState.Unchecked)

    def _on_all_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            for r in range(self._tree.topLevelItemCount()):
                self._tree.topLevelItem(r).setCheckState(COL_SHOW, Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        finally:
            self._syncing = False
        self.shown_changed.emit()

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._syncing or column != COL_SHOW or item.parent() is not None:
            return
        n = self._tree.topLevelItemCount()
        self._syncing = True
        try:
            self._show_checkbox.setChecked(n > 0 and len(self.shown_structures()) == n)
        finally:
            self._syncing = False
        self.shown_changed.emit()

    # --- selection and the exact count ---------------------------------------------------------------

    def _item(self, number: int, formula: int | None = None) -> QTreeWidgetItem:
        for r in range(self._tree.topLevelItemCount()):
            item = self._tree.topLevelItem(r)
            if item.data(COL_SHOW, _ROLE_HIT)[0] == number:
                return item if formula is None else item.child(formula)
        raise ValueError(f"structure B{number} is not listed")

    def selected(self) -> tuple[int, int] | None:
        """(structure number, formula index) of the row selected; a structure's row is its first formula."""
        items = self._tree.selectedItems()
        if not items:
            return None
        number, formula = items[0].data(COL_SHOW, _ROLE_HIT)
        return number, (0 if formula is None else formula)

    def select(self, number: int | None, formula: int | None = None) -> None:
        """Select a structure's row (or, with `formula`, one of its formulas' rows), as a click does."""
        if number is None:
            self._tree.clearSelection()
            return
        item = self._item(number, formula)
        if formula is not None:
            item.parent().setExpanded(True)
        self._tree.setCurrentItem(item)

    def _on_selection(self) -> None:
        where = self.selected()
        self._exact_button.setEnabled(where is not None)
        self.structure_selected.emit(where[0] if where is not None else None)

    def _request_exact(self) -> None:
        where = self.selected()
        if where is not None:
            self.exact_count_requested.emit(*where)

    def request_exact(self, number: int, formula: int = 0) -> None:
        """As selecting the row and pressing "Count selected exactly"."""
        self.select(number, formula if formula else None)
        self.exact_count_requested.emit(number, formula)

    def set_exact_text(self, number: int, formula: int, text: str, tip: str = "") -> None:
        """The cell "Exact count" of a formula; the first formula's also in its structure's row."""
        self._exact[(number, formula)] = (text, tip)
        items = [self._item(number, formula)]
        if formula == 0:
            items.append(self._item(number))
        for item in items:
            item.setText(COL_EXACT, text)
            item.setToolTip(COL_EXACT, tip or _EXACT_TIP)

    def set_exact(self, number: int, formula: int, counted) -> None:
        self.set_exact_text(number, formula, *exact_cell(counted))

    # --- reading back (tests, the hover text) ---------------------------------------------------------

    def rows(self) -> list[list[str]]:
        """The text of every structure's row."""
        return [
            [self._tree.topLevelItem(r).text(c) for c in range(self._tree.columnCount())]
            for r in range(self._tree.topLevelItemCount())
        ]

    def formula_rows(self, number: int) -> list[list[str]]:
        item = self._item(number)
        return [[item.child(k).text(c) for c in range(self._tree.columnCount())] for k in range(item.childCount())]

    def cell_tooltip(self, number: int, column: int, formula: int | None = None) -> str:
        return self._item(number, formula).toolTip(column)

    def all_texts(self) -> list[str]:
        """Every text and tooltip the section shows (for the wording test)."""
        texts = [self._button.text(), self._button.toolTip(), self._title.text(), self._status.text(), self._show_checkbox.text(),
                 self._show_checkbox.toolTip(), self._exact_button.text(), self._exact_button.toolTip(), self._exact_action.text(),
                 self._elements_label.toolTip(), self._lower_spin.toolTip()]  # fmt: skip
        texts += [text for column in _COLUMNS for text in column]
        for r in range(self._tree.topLevelItemCount()):
            item = self._tree.topLevelItem(r)
            for row in (item, *(item.child(k) for k in range(item.childCount()))):
                for c in range(self._tree.columnCount()):
                    texts += [row.text(c), row.toolTip(c)]
        return texts

    def is_listed(self) -> bool:
        return not self._tree.isHidden()
