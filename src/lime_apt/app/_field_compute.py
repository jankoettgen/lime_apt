"""Requests, results and background workers of the field view (issue #47). No Qt widgets.

Two kinds of computation go through the view's `CachedRunMixin`, told apart by the first element
of their cache key:

- `"field-pairs"` (`PairsRequest`, `PairsWorker`): the charge state detection of
  `lime_apt.analysis.charge_states` for a tolerance and the ranges in use, and the number of ions in
  every range. The detection takes up to several seconds on a range file with 50 ranges, so it
  does not run on the GUI thread; the view shows its table when it is there.
- `"field"` (`FieldRequest`, `FieldWorker`): for the ticked pairs, `lime_apt.analysis.field.field_map`
  three times -- over the whole measurement (one bin), along it (the course) and over the detector
  (the map, optionally in sections of the measurement; for a top or side view, issue #72,
  `field_projection_map` instead) -- plus the spectrum around each pair and, with a background,
  `sideband_conflicts`. Results of the same settings with another map share the whole measurement
  and the course (`FieldParts`, `field_parts_key`): only the map is computed for them.

The event selection (singles only, multiples only, without events that hold several ions of the
pair's element) is applied through the detector coordinates handed to `field_map`: an ion that is
left out gets NaN for both coordinates, which `field_map` does not put in any bin
(`_MaskedDetector`). The core has no ion filter of its own. For the whole measurement and the
course every ion gets the coordinate 0 (one detector bin of 1000 mm); an ion's position in the
measurement, which the course bins by, does not depend on its coordinates. The grid of the map is
made from the ions that are kept, so a selection that leaves out the edge of the detector shifts its
extent a little; the bins lie on multiples of their size either way.

The results are cached with `cache_nbytes`, which counts the arrays in the nested results
(`_result_cache.result_nbytes`).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, replace

import numpy as np
from PySide6.QtCore import Signal

from lime_apt.analysis.charge_states import (
    ChargeStatePair,
    RangeChargeState,
    charge_state_pairs,
    range_charge_states,
)
from lime_apt.analysis.depth import SectionDepths, depth_direction, section_depths
from lime_apt.analysis.field import (
    CONFIDENCE,
    MIN_COUNTS,
    FieldMap,
    PlannedMap,
    ProjectionFieldMap,
    SidebandBackground,
    SidebandConflict,
    compute_field_maps,
    field_map_plan,
    field_projection_map_plan,
    sideband_conflicts,
)
from lime_apt.analysis.multiplicity import projection_edges
from lime_apt.app._busy import CancellableBusyThread
from lime_apt.app._field_selection import pair_spec, species_compositions
from lime_apt.app._projection_control import DETECTOR
from lime_apt.core.events import EVENT_BLOCK, event_blocks
from lime_apt.core.pairs import Cancelled
from lime_apt.core.projection import Projection
from lime_apt.io.rrng import RrngData, assign_species

EVENTS_ALL = "all"
EVENTS_SINGLES = "singles"
EVENTS_MULTIPLES = "multiples"
# Pixel size (nm) of the maps of a projection (issue #72). 5 nm, not 2: a pixel needs `MIN_COUNTS`
# ions of the pair, and on a measured dataset with some 8000 ions in a pair not one pixel of 2 nm
# had them.
DEFAULT_PIXEL_SIZE = 5.0

# One detector bin of this size holds every ion at coordinate 0 (see the module docstring).
_ONE_BIN = 1000.0
# At most this many bins in a spectrum window.
_MAX_SPECTRUM_BINS = 1000
# The spectrum is counted this far (Da) beyond the ranges, so that the view can be zoomed out to
# the surroundings of the peaks. 2 Da holds the neighboring isotopes and the tail of a strong peak
# (Al2+: the tail reaches more than 1 Da) and keeps the histogram at a few hundred bins.
SPECTRUM_MARGIN = 2.0
_NO_COORDINATE = "no finite detector coordinate"


# --- requests -------------------------------------------------------------------------------


@dataclass(frozen=True)
class PairsRequest:
    """The detection of charge state pairs for `tolerance` (Da) and the species assignment of the
    ranges in use (`_result_cache.species_assignment_key`)."""

    tolerance: float
    ranges_key: tuple | None

    @property
    def key(self) -> tuple:
        return ("field-pairs", round(float(self.tolerance), 6), self.ranges_key)


@dataclass(frozen=True)
class FieldRequest:
    """Everything that determines the field results of a set of pairs; `key` is the cache key.

    `pairs` are `_field_selection.pair_spec` tuples (element, lower charge, isotopes, ranges).
    `background` is None or (width, gap of the higher peak, width, gap of the lower peak) in Da,
    width 0 meaning each range's own width; the two peaks get their own sidebands through the
    per-range setting of `SidebandBackground` (`pair_background`).
    `map_view` (issue #72) is the map: `DETECTOR` (the detector map, of `bin_size` mm in
    `map_sections`), or the top or side view (at `theta` degrees) of the reconstruction, of
    `pixel_size` nm, over the whole measurement.
    The display settings (field or log10 CSR, the pair and section on show, color scale, theme) are
    not in it, nor the tolerance (the pairs carry their ranges)."""

    pairs: tuple
    events: str
    exclude_several: bool
    background: tuple[float, float, float, float] | None
    bin_size: float
    map_sections: int
    course_sections: int
    ranges_key: tuple | None
    map_view: str = DETECTOR
    theta: float = 0.0
    pixel_size: float = DEFAULT_PIXEL_SIZE

    def projection(self) -> Projection | None:
        """The projection of the map, None for the detector map."""
        return None if self.map_view == DETECTOR else Projection(self.map_view, self.theta)

    @property
    def map_key(self) -> tuple:
        projection = self.projection()
        if projection is None:
            return (DETECTOR,)
        return (*projection.key, round(float(self.pixel_size), 6))

    @property
    def key(self) -> tuple:
        return (
            "field",
            self.pairs,
            self.events,
            self.exclude_several,
            self.background,
            round(float(self.bin_size), 6),
            self.map_sections,
            self.course_sections,
            self.ranges_key,
            (MIN_COUNTS, CONFIDENCE),
            self.map_key,
        )


def field_parts_key(key: tuple) -> tuple | None:
    """What field results share whatever their map (`FieldResult.parts`: the whole measurement and
    the course of every pair): the key without the map's settings. None for another key."""
    if not key or key[0] != "field":
        return None
    _, pairs, events, exclude, background, _bin, _sections, course_sections, ranges_key, constants, *_ = key
    return ("field-parts", pairs, events, exclude, background, course_sections, ranges_key, constants)


# --- results --------------------------------------------------------------------------------


def _arrays_nbytes(obj) -> int:
    """The `nbytes` of the NumPy array fields of a dataclass (one level)."""
    return sum(
        int(value.nbytes)
        for value in (getattr(obj, f.name) for f in dataclasses.fields(obj))
        if isinstance(value, np.ndarray)
    )


@dataclass
class PairsResult:
    """The detected pairs, the charge state of every atomic-ion range (by range index), the number
    of ions in every range and the compositions of the species the ranges belong to
    (`_field_selection.species_compositions`: a dimer made of one of them is a warning), for one
    tolerance and set of ranges."""

    tolerance: float
    ranges_key: tuple | None
    pairs: list[ChargeStatePair]
    states: dict[int, RangeChargeState]
    range_counts: np.ndarray
    compositions: frozenset = frozenset()

    def cache_nbytes(self) -> int:
        return int(self.range_counts.nbytes)


@dataclass
class SpectrumWindow:
    """The mass spectrum around the ranges of one charge state of a pair: histogram `counts` in
    `edges`, the ranges (`lo`, `hi`) in it, and, with a background, its sidebands. `edges` reach
    `SPECTRUM_MARGIN` beyond the ranges and the sidebands; `view` (low, high) is the part first
    shown: the ranges or the sidebands with some margin."""

    edges: np.ndarray
    counts: np.ndarray
    ranges: list[tuple[float, float]]
    sidebands: list[tuple[float, float]]
    view: tuple[float, float]


@dataclass
class PairField:
    """The results for one pair: the field map of the whole measurement (`overall`, one bin), along
    it (`course`), over the detector (`detector`) or on the pixels of a projection (`projection`,
    issue #72; the other of the two None) -- None where no ion was left to put in a bin --
    the spectrum around its two charge states and the sideband conflicts (with a background)."""

    pair: ChargeStatePair
    overall: FieldMap | None
    course: FieldMap | None
    detector: FieldMap | None
    spectrum_high: SpectrumWindow
    spectrum_low: SpectrumWindow
    conflicts: list[SidebandConflict] = field(default_factory=list)
    projection: ProjectionFieldMap | None = None

    def cache_nbytes(self) -> int:
        total = 0
        for fm in (self.overall, self.course, self.detector):
            if fm is not None:
                total += int(fm.x_edges.nbytes + fm.y_edges.nbytes) + _arrays_nbytes(fm.result)
        if self.projection is not None:
            total += int(self.projection.h_edges.nbytes + self.projection.v_edges.nbytes)
            total += _arrays_nbytes(self.projection.result)
        for window in (self.spectrum_high, self.spectrum_low):
            total += int(window.edges.nbytes + window.counts.nbytes)
        return total


@dataclass
class FieldParts:
    """What a field result shares with the results of other maps (`field_parts_key`): per pair (its
    `pair_spec`) the whole measurement and the course, and the course's depths. A request for
    another map starts from them (`FieldWorker`): only the map is computed."""

    pairs: dict
    course_depth: SectionDepths | None


@dataclass
class FieldResult:
    """`course_depth` and `map_depth`: the depth (nm below the top of the reconstruction) of the
    sections of the course and of the detector map (`lime_apt.analysis.depth.section_depths`),
    the same for every pair; `map_depth` None for a projection. `parts`: see `FieldParts`."""

    request: FieldRequest
    pairs: list[PairField]
    course_depth: SectionDepths | None = None
    map_depth: SectionDepths | None = None
    parts: FieldParts | None = None

    def cache_nbytes(self) -> int:
        # the parts are the pairs' own `overall` and `course` again, counted there
        total = sum(p.cache_nbytes() for p in self.pairs)
        for depth in (self.course_depth, self.map_depth):
            if depth is not None:
                total += int(depth.mean.nbytes + depth.low.nbytes + depth.high.nbytes)
                total += sum(int(q.nbytes) for q in (depth.q_low, depth.q_high) if q is not None)
        return total


# --- selecting ions through the detector coordinates ------------------------------------------


class _MaskedDetector:
    """Detector coordinates (or 0 for every ion) with NaN for the ions a selection leaves out; just
    enough of an array for `field_map`: `size` and slicing."""

    def __init__(self, values, keep, size: int) -> None:
        self._values = values
        self._keep = keep
        self.size = int(size)

    def __getitem__(self, key):
        if not isinstance(key, slice):
            raise TypeError("only slices are supported")
        start, stop, _ = key.indices(self.size)
        if self._values is None:
            block = np.zeros(stop - start)
        else:
            block = np.array(self._values[start:stop], dtype=np.float64)
        if self._keep is not None:
            block[~self._keep(start, stop)] = np.nan
        return block


class _EventKeep:
    """Which ions an event selection keeps, per block of ions."""

    def __init__(self, epos, events: str, excluded) -> None:
        self._mult = epos.mult
        self._event = epos.event
        self._events = events
        self._excluded = excluded  # per event: True where it holds several ions of the element

    def __call__(self, start: int, stop: int) -> np.ndarray:
        keep = np.ones(stop - start, dtype=bool)
        if self._events == EVENTS_SINGLES:
            keep &= np.asarray(self._mult[start:stop]) == 1
        elif self._events == EVENTS_MULTIPLES:
            keep &= np.asarray(self._mult[start:stop]) > 1
        if self._excluded is not None:
            keep &= ~self._excluded[np.asarray(self._event[start:stop], dtype=np.int64)]
        return keep


def events_with_several(epos, ranges: RrngData, element: str, cancel) -> np.ndarray:
    """Per event: whether it holds more than one ion of `element` (ions of the species made of that
    one atom, in any range, any charge, any isotope). Two flags per event, so 2 bytes per event."""
    species = [i for i, composition in enumerate(ranges.species_composition) if composition == ((element, 1),)]
    n_events = int(epos.event[-1]) + 1
    seen = np.zeros(n_events, dtype=bool)
    several = np.zeros(n_events, dtype=bool)
    for start, stop in event_blocks(epos.event, EVENT_BLOCK):
        if cancel.is_set():
            raise Cancelled()
        assigned = assign_species(np.asarray(epos.m_n[start:stop]), ranges, on_overlap="mark")
        events = np.asarray(epos.event[start:stop], dtype=np.int64)[np.isin(assigned, species)]
        if events.size:
            unique, counts = np.unique(events, return_counts=True)
            several[unique[(counts > 1) | seen[unique]]] = True
            seen[unique] = True
    return several


# --- workers --------------------------------------------------------------------------------


class PairsWorker(CancellableBusyThread):
    """Detects the charge state pairs and counts the ions of every range off the GUI thread."""

    finished_result = Signal(object, object, object)
    failed = Signal(str)

    def __init__(self, epos, ranges: RrngData, request: PairsRequest, parent=None) -> None:
        super().__init__(parent)
        self._epos = epos
        self._ranges = ranges
        self._request = request

    def run(self) -> None:
        try:
            result = self._compute()
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if self.cancel_event.is_set():
            self.cancelled.emit()
            return
        self.finished_result.emit(result, None, None)

    def _compute(self) -> PairsResult:
        ranges, request = self._ranges, self._request
        pairs = charge_state_pairs(ranges, tolerance=request.tolerance)
        states = {s.range_index: s for s in range_charge_states(ranges, tolerance=request.tolerance)}
        n_ranges = ranges.range_lower.size
        own = replace(ranges, range_species=np.arange(n_ranges, dtype=np.int64))
        counts = np.zeros(n_ranges, dtype=np.int64)
        m_n = self._epos.m_n
        for start in range(0, m_n.size, EVENT_BLOCK):
            if self.cancel_event.is_set():
                raise Cancelled()
            index = assign_species(np.asarray(m_n[start : start + EVENT_BLOCK]), own, on_overlap="mark")
            counts += np.bincount(index[index >= 0], minlength=n_ranges)
        return PairsResult(
            request.tolerance, request.ranges_key, pairs, states, counts, species_compositions(ranges)
        )


def pair_background(pair: ChargeStatePair, setting) -> SidebandBackground | None:
    """The sidebands of `pair` for a request's `background` setting: each range of the higher
    charge state gets the first width and gap, each range of the lower one the second (a width of 0
    is the range's own width). None for no background."""
    if setting is None:
        return None
    width_high, gap_high, width_low, gap_low = setting
    per_range = {i: (width_high or None, gap_high) for i in pair.high_ranges}
    per_range.update({i: (width_low or None, gap_low) for i in pair.low_ranges})
    return SidebandBackground(per_range=per_range)


def _spectrum_window(
    ranges: RrngData, indices, background: SidebandBackground | None
) -> tuple[float, float, int, list, list, tuple[float, float]]:
    """(low, high, number of bins, ranges, sidebands, view) of the window around the ranges
    `indices`. `view` is what is shown first: the ranges plus two range widths on each side, or the
    sidebands plus half a width. The window that is counted reaches `SPECTRUM_MARGIN` beyond the
    ranges (and over the whole view), at most `_MAX_SPECTRUM_BINS` bins, about ten to a range."""
    lows = [float(ranges.range_lower[i]) for i in indices]
    highs = [float(ranges.range_upper[i]) for i in indices]
    width = max(h - lo for lo, h in zip(lows, highs, strict=True))
    lo, hi = min(lows), max(highs)
    sidebands = []
    pad = 2 * width
    if background is not None:
        pad = 0.5 * width
        for i in indices:
            left, right, _ = background.sidebands(ranges, i)
            sidebands += [left, right]
            lo, hi = min(lo, left[0]), max(hi, right[1])
    view = (lo - pad, hi + pad)
    lo, hi = min(view[0], min(lows) - SPECTRUM_MARGIN), max(view[1], max(highs) + SPECTRUM_MARGIN)
    step = max(width / 10, (hi - lo) / _MAX_SPECTRUM_BINS)
    n_bins = max(int(np.ceil((hi - lo) / step)), 1)
    return lo, lo + n_bins * step, n_bins, list(zip(lows, highs, strict=True)), sidebands, view


class FieldWorker(CancellableBusyThread):
    """Runs `field_map` for the ticked pairs, counts the spectra around them and checks the sidebands,
    off the GUI thread. `pairs` are the ticked pairs restricted to the chosen isotopes, in table order.
    The map is the detector map or, for a projection (issue #72), `field_projection_map` on the
    reconstruction. `parts` (`FieldParts` of a cached result with the same settings but another
    map) give the whole measurement and the course: then only the map is computed."""

    finished_result = Signal(object, object, object)
    failed = Signal(str)

    def __init__(self, epos, ranges: RrngData, request: FieldRequest, pairs, parent=None, parts: FieldParts | None = None) -> None:
        super().__init__(parent)
        self._epos = epos
        self._ranges = ranges
        self._request = request
        self._pairs = list(pairs)
        self.parts = parts

    def run(self) -> None:
        try:
            result = self._compute()
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if self.cancel_event.is_set():
            self.cancelled.emit()
            return
        self.finished_result.emit(result, None, None)

    def _field_map_plan(self, det_x, det_y, bin_size, sections, min_counts) -> PlannedMap | None:
        """`field_map_plan`; None where the selection left no ion to put in a bin."""
        try:
            return field_map_plan(self._epos.event, det_x, det_y, bin_size, sections, min_counts)
        except ValueError as exc:
            if _NO_COORDINATE in str(exc):
                return None
            raise

    def _compute(self) -> FieldResult:
        epos, ranges, request = self._epos, self._ranges, self._request
        n = int(epos.m_n.size)
        projection = request.projection()
        shared = self.parts.pairs if self.parts is not None else {}
        edges = None  # the pixels of a projection: those of every ion, the same for every pair
        several: dict[str, np.ndarray] = {}
        out = []
        backgrounds = []
        for pair in self._pairs:
            background = pair_background(pair, request.background)
            backgrounds.append(background)
            excluded = None
            if request.exclude_several:
                if pair.element not in several:
                    several[pair.element] = events_with_several(epos, ranges, pair.element, self.cancel_event)
                excluded = several[pair.element]
            keep = None
            if request.events != EVENTS_ALL or excluded is not None:
                keep = _EventKeep(epos, request.events, excluded)
            spec = pair_spec(pair)
            # the whole measurement, the course and the map in one pass over the ions (issue #91)
            planned = []
            if spec in shared:
                overall, course = shared[spec]
            else:
                zero = _MaskedDetector(None, keep, n)
                overall_plan = self._field_map_plan(zero, zero, _ONE_BIN, 1, 0)
                course_plan = self._field_map_plan(zero, zero, _ONE_BIN, request.course_sections, MIN_COUNTS)
                planned += [p for p in (overall_plan, course_plan) if p is not None]
                overall = None if overall_plan is None else overall_plan.layout
                course = None if course_plan is None else course_plan.layout
            detector = projected = None
            if projection is None:
                map_plan = self._field_map_plan(
                    _MaskedDetector(epos.det_x, keep, n),
                    _MaskedDetector(epos.det_y, keep, n),
                    request.bin_size,
                    request.map_sections,
                    MIN_COUNTS,
                )
                detector = None if map_plan is None else map_plan.layout
            else:
                if edges is None:
                    edges = projection_edges(epos.x, epos.y, epos.z, request.pixel_size, projection, cancel=self.cancel_event)
                map_plan = field_projection_map_plan(
                    epos.event, epos.x, epos.y, epos.z, projection, request.pixel_size, MIN_COUNTS,
                    self.cancel_event, keep=keep, edges=edges,
                )  # fmt: skip
                projected = map_plan.layout
            if map_plan is not None:
                planned.append(map_plan)
            if planned:
                compute_field_maps(
                    epos.m_n, epos.event, ranges, pair, planned, self.cancel_event, background=background
                )
            conflicts = sideband_conflicts(ranges, pair, background) if background is not None else []
            out.append([pair, overall, course, detector, conflicts, projected])
        windows = self._spectra([entry[0] for entry in out], backgrounds)
        pairs = [
            PairField(pair, overall, course, detector, high, low, conflicts, projected)
            for (pair, overall, course, detector, conflicts, projected), (high, low) in zip(out, windows, strict=True)
        ]
        direction = depth_direction(epos.z)
        if self.parts is not None and self.parts.course_depth is not None:
            course_depth = self.parts.course_depth
        else:
            course_depth = section_depths(epos.z, epos.event, request.course_sections, self.cancel_event, direction)
        map_depth = None
        if projection is None:
            # the map's sections also with the depth range shown at the slider (0.1-99.9 % quantiles)
            map_depth = section_depths(epos.z, epos.event, request.map_sections, self.cancel_event, direction, quantiles=True)
        parts = FieldParts({pair_spec(p.pair): (p.overall, p.course) for p in pairs}, course_depth)
        return FieldResult(request, pairs, course_depth, map_depth, parts)

    def _spectra(self, pairs, backgrounds) -> list[tuple[SpectrumWindow, SpectrumWindow]]:
        """The spectrum around both charge states of every pair (`backgrounds`: the sidebands of
        each, or None), in one pass over the ions."""
        ranges = self._ranges
        specs = []
        for pair, background in zip(pairs, backgrounds, strict=True):
            for indices in (pair.high_ranges, pair.low_ranges):
                specs.append(_spectrum_window(ranges, indices, background))
        counts = [np.zeros(spec[2], dtype=np.int64) for spec in specs]
        m_n = self._epos.m_n
        for start in range(0, m_n.size, EVENT_BLOCK):
            if self.cancel_event.is_set():
                raise Cancelled()
            block = np.asarray(m_n[start : start + EVENT_BLOCK], dtype=np.float64)
            for spec, histogram in zip(specs, counts, strict=True):
                lo, hi, n_bins = spec[:3]
                histogram += np.histogram(block, bins=n_bins, range=(lo, hi))[0]
        windows = [
            SpectrumWindow(np.linspace(spec[0], spec[1], spec[2] + 1), histogram, spec[3], spec[4], spec[5])
            for spec, histogram in zip(specs, counts, strict=True)
        ]
        return [(windows[2 * k], windows[2 * k + 1]) for k in range(len(pairs))]
