"""Frozen copy of the charge state ratio of `lime_apt.analysis.field` and the ratio over events of
`lime_apt.analysis.event_ratio`, and the errors over events of `lime_apt.analysis.composition`, as of
commit 3d6c4f5 (before issue #91 put them on threads and computed the whole measurement, the course
and the map in one pass, and the atom fractions of all elements in one), the reference the tests
and `studies/performance/20_field_bit_identical.py` compare against bit for bit. The functions are
verbatim; the data classes and helpers they use (`ChargeStateRatio`, `FieldMap`, `_detector_edges`,
`field_from_csr`, ...) are the package's, which #91 does not change. Not a test module (no `test_`
prefix).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from dataclasses import replace

import numpy as np
from scipy.special import gammaincinv

from lime_apt.analysis.charge_states import ChargeStatePair
from lime_apt.analysis.composition import (
    AtomicComposition,
    MeanFragmentSize,
    MolecularIonFraction,
)
from lime_apt.analysis.event_ratio import BinnedRatio
from lime_apt.analysis.field import (
    CONFIDENCE,
    MIN_COUNTS,
    MIN_NUMERATOR,
    ChargeStateRatio,
    FieldMap,
    ProjectionFieldMap,
    SidebandBackground,
    _detector_edges,
    field_error_from_csr,
    field_from_csr,
)
from lime_apt.analysis.multiplicity import projection_edges
from lime_apt.core.events import EVENT_BLOCK, event_blocks, events_in_order
from lime_apt.core.pairs import Cancelled
from lime_apt.core.projection import Projection
from lime_apt.io.field_coefficients import csr_coefficients_for
from lime_apt.io.rrng import RrngData, assign_species

# --- frozen from analysis.event_ratio ---

def _groups(
    event: np.ndarray,
    numerator: np.ndarray,
    denominator: np.ndarray | None,
    bin_index: np.ndarray | None,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(z_group, n_group, bin_group)`: the sums of `Z` and `N` of every (bin, event) group of
    these ions, ordered by bin, then event, and each group's bin. Ions outside `0..n_bins-1`
    or with both weights 0 belong to no group."""
    z = np.asarray(numerator, dtype=np.float64)
    n = np.ones(event.size) if denominator is None else np.asarray(denominator, dtype=np.float64)
    b = np.zeros(event.size, dtype=np.int64) if bin_index is None else np.asarray(bin_index, np.int64)

    keep = (b >= 0) & (b < n_bins) & ((z != 0) | (n != 0))
    event, z, n, b = event[keep].astype(np.int64), z[keep], n[keep], b[keep]
    if not event.size:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
    if np.all(event[1:] >= event[:-1]):
        return _groups_of_ordered_events(event, z, n, b, n_bins)
    span = int(event.max()) - int(event.min()) + 1
    key = b * span + (event - int(event.min()))
    del b
    groups, inverse = np.unique(key, return_inverse=True)
    del key
    z_group = np.bincount(inverse, weights=z)
    n_group = np.bincount(inverse, weights=n)
    return z_group, n_group, groups // span


def _groups_of_ordered_events(event, z, n, b, n_bins):
    """`_groups` for kept ions whose events are in order (issue #68): a stable sort by bin keeps
    the event order within each bin, so groups are runs of equal (bin, event), in the order of
    `np.unique`'s keys, and each group's ions stay in their order -- the same sums, 1.6 times as
    fast as `np.unique` on 4 million ions (a radix sort for 16-bit bins)."""
    small = np.int16 if n_bins <= np.iinfo(np.int16).max else np.int64
    order = np.argsort(b.astype(small), kind="stable")
    b, event, z, n = b[order], event[order], z[order], n[order]
    new = np.empty(b.size, dtype=bool)
    new[0] = True
    np.not_equal(b[1:], b[:-1], out=new[1:])
    new[1:] |= event[1:] != event[:-1]
    group = np.cumsum(new) - 1
    z_group = np.bincount(group, weights=z)
    n_group = np.bincount(group, weights=n)
    return z_group, n_group, b[new]


def ratio_over_event_blocks(ion_blocks: Callable[[], Iterable[tuple]], n_bins: int = 1) -> BinnedRatio:
    """`ratio_over_events` for ions delivered in blocks, for a caller that makes a per-ion input
    (e.g. a bin index) block by block instead of over all ions at once.

    `ion_blocks()` returns an iterable of `(event, numerator, denominator, bin_index)` blocks
    (`denominator`/`bin_index` may be None, as for `ratio_over_events`). It is called twice and
    must give the same blocks both times. Each block holds whole events, and every event of a
    later block comes after those of earlier blocks (blocks of `event_blocks` do); then the result
    is bit-identical to `ratio_over_events` over the concatenated blocks.
    """

    def groups():
        """Per block: the (bin, event) groups of the block's ions, as `_groups` gives them."""
        for event, numerator, denominator, bin_index in ion_blocks():
            yield _groups(np.asarray(event), numerator, denominator, bin_index, n_bins)

    return ratio_from_group_blocks(groups, n_bins)


def ratio_from_group_blocks(group_blocks: Callable[[], Iterable[tuple]], n_bins: int = 1) -> BinnedRatio:
    """`ratio_over_event_blocks` from the blocks' (bin, event) groups (`_groups` of each block):
    `group_blocks()` is called twice and must give the same groups in the same block order both
    times -- groups kept from one pass over the ions, or computed again (issue #68: the
    proxigrams keep them, and compute them twice only when memory is short)."""
    z_sum = np.zeros(n_bins)
    n_sum = np.zeros(n_bins)
    z_sq_sum = np.zeros(n_bins)
    n_events = np.zeros(n_bins, dtype=np.intp)
    n_groups = 0
    for z_group, n_group, bin_group in group_blocks():
        np.add.at(z_sum, bin_group, z_group)
        np.add.at(n_sum, bin_group, n_group)
        np.add.at(z_sq_sum, bin_group, z_group**2)
        n_events += np.bincount(bin_group, minlength=n_bins)
        n_groups += bin_group.size
    if n_groups == 0:
        # `np.bincount` of no groups is int64 even with weights: what this returned all along
        z_sum = n_sum = z_sq_sum = np.bincount(np.zeros(0, np.intp), weights=np.zeros(0), minlength=n_bins)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(n_sum > 0, z_sum / n_sum, np.nan)
        sum_sq = np.zeros(n_bins) if n_groups else z_sq_sum
        for z_group, n_group, bin_group in group_blocks():
            residual = z_group - ratio[bin_group] * n_group
            np.add.at(sum_sq, bin_group, residual**2)
        variance = n_events / (n_events - 1.0) * sum_sq / n_sum**2
    ratio_err = np.where((n_events >= 2) & (n_sum > 0), np.sqrt(variance), np.nan)
    numerator_err = np.sqrt(z_sq_sum)
    return BinnedRatio(
        ratio=ratio,
        ratio_err=ratio_err,
        numerator=z_sum,
        numerator_err=numerator_err,
        denominator=n_sum,
        n_events=n_events,
    )


def ratio_over_events(
    event: np.ndarray,
    numerator: np.ndarray,
    denominator: np.ndarray | None = None,
    bin_index: np.ndarray | None = None,
    n_bins: int = 1,
) -> BinnedRatio:
    """Per-bin ratio `sum Z / sum N` over ions, with its error over events (module docstring).

    `event`, `numerator` (`Z_i`) and, if given, `denominator` (`N_i`, default 1 per ion) and
    `bin_index` (default: every ion in bin 0) are per-ion arrays of equal length. An ion with a
    `bin_index` outside `0..n_bins-1`, or with both weights 0, is ignored; it does not count
    as a contribution of its event either.
    """
    event = np.asarray(event)
    numerator = np.asarray(numerator)
    if denominator is not None:
        denominator = np.asarray(denominator)
    if bin_index is not None:
        bin_index = np.asarray(bin_index)
    sizes = {event.size, numerator.size}
    sizes |= {a.size for a in (denominator, bin_index) if a is not None}
    if len(sizes) != 1:
        raise ValueError("event, numerator, denominator and bin_index must have the same length")

    if events_in_order(event):
        blocks = list(event_blocks(event, EVENT_BLOCK))
    else:
        blocks = [(0, event.size)]

    def ion_blocks():
        for start, stop in blocks:
            yield (
                event[start:stop],
                numerator[start:stop],
                None if denominator is None else denominator[start:stop],
                None if bin_index is None else bin_index[start:stop],
            )

    return ratio_over_event_blocks(ion_blocks, n_bins)


# --- frozen from analysis.field ---


def _range_index(m_n: np.ndarray, ranges: RrngData) -> np.ndarray:
    """Index of the range every ion falls in, -1 for none and -2 where ranges overlap: species
    assignment (`assign_species`, with its boundary rules) with every range a species of its own."""
    per_range = replace(ranges, range_species=np.arange(ranges.range_lower.size, dtype=np.int64))
    return assign_species(m_n, per_range, on_overlap="mark")


def charge_state_ratio(
    m_n: np.ndarray,
    event: np.ndarray,
    ranges: RrngData,
    pair: ChargeStatePair,
    bins: Callable[[int, int], np.ndarray] | None = None,
    n_bins: int = 1,
    min_counts: float = 0,
    cancel: threading.Event | None = None,
    *,
    min_numerator: float = MIN_NUMERATOR,
    confidence: float = CONFIDENCE,
    background: SidebandBackground | None = None,
) -> ChargeStateRatio:
    """CSR = C(n+1) / C(n) of `pair` (Tegg et al., equation 13) and the field from it, per bin,
    with both errors (`ChargeStateRatio`).

    `m_n` and `event` are per-ion arrays (a memory map will do), `event` in order as `read_epos`
    gives it; the ions go in blocks of whole events. `pair` names the ranges of the two charge
    states (`lime_apt.analysis.charge_states`, proposed or chosen by hand); an ion counts for a
    range by the rules of `assign_species`, ions where ranges overlap count for none. `bins(start,
    stop)` gives the bin index (0 ... n_bins-1, or -1 to leave the ion out) of the ions
    start ... stop-1; without it every ion is in bin 0. A bin counts when both peaks together have
    `min_counts` (default 0) and gets a value when the higher charge state has `min_numerator`
    (default 1), else an upper bound at `confidence` (default 0.95); see `ChargeStateRatio`.
    `background` (default None: none) subtracts a local background from sidebands
    (`SidebandBackground`; check them with `sideband_conflicts` first). `cancel` is a
    `threading.Event`; when it is set, the next block raises `Canceled`.

    Different elements give different fields from the same volume, and absolute values are model
    values (module docstring)."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie between 0 and 1")
    event = np.asarray(event)
    if not events_in_order(event):
        raise ValueError("event must be in order (ions grouped by event, events ascending)")
    blocks = list(event_blocks(event, EVENT_BLOCK))
    high_ranges = np.asarray(pair.high_ranges, dtype=np.int64)
    low_ranges = np.asarray(pair.low_ranges, dtype=np.int64)

    def ion_blocks():
        for start, stop in blocks:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            index = _range_index(np.asarray(m_n[start:stop]), ranges)
            high = np.isin(index, high_ranges).astype(np.float64)
            low = np.isin(index, low_ranges).astype(np.float64)
            bin_index = None if bins is None else np.asarray(bins(start, stop))
            yield event[start:stop], high, low, bin_index

    if background is None:
        counted = ratio_over_event_blocks(ion_blocks, n_bins)
        return _derived(pair, counted, min_counts, min_numerator, confidence)
    return _with_background(
        m_n, event, ranges, pair, blocks, bins, n_bins, min_counts, cancel, min_numerator, confidence, background
    )


def _with_background(
    m_n, event, ranges, pair, blocks, bins, n_bins, min_counts, cancel, min_numerator, confidence, background
) -> ChargeStateRatio:
    """`charge_state_ratio` with a sideband background: the event sums take every sideband ion
    with its negative weight; gross counts, background and its variance per bin come from the
    first of the two passes of `ratio_over_event_blocks`."""
    sides = {
        "high": [background.sidebands(ranges, i) for i in pair.high_ranges],
        "low": [background.sidebands(ranges, i) for i in pair.low_ranges],
    }
    high_ranges = np.asarray(pair.high_ranges, dtype=np.int64)
    low_ranges = np.asarray(pair.low_ranges, dtype=np.int64)
    sums = {name: np.zeros(n_bins) for name in ("high", "low", "high_bg", "low_bg", "high_var", "low_var")}
    passes = [0]

    def sideband_weight(values, which):
        weight = np.zeros(values.size)
        for left, right, w in sides[which]:
            inside = ((values >= left[0]) & (values < left[1])) | ((values > right[0]) & (values <= right[1]))
            weight[inside] += w
        return weight

    def ion_blocks():
        passes[0] += 1
        for start, stop in blocks:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            values = np.asarray(m_n[start:stop])
            index = _range_index(values, ranges)
            high = np.isin(index, high_ranges).astype(np.float64)
            low = np.isin(index, low_ranges).astype(np.float64)
            high_bg = sideband_weight(values, "high")
            low_bg = sideband_weight(values, "low")
            bin_index = np.zeros(stop - start, dtype=np.int64) if bins is None else np.asarray(bins(start, stop))
            if passes[0] == 1:
                ok = (bin_index >= 0) & (bin_index < n_bins)
                b = bin_index[ok]
                for name, values_ in (("high", high), ("low", low), ("high_bg", high_bg), ("low_bg", low_bg)):
                    sums[name] += np.bincount(b, weights=values_[ok], minlength=n_bins)
                sums["high_var"] += np.bincount(b, weights=high_bg[ok] ** 2, minlength=n_bins)
                sums["low_var"] += np.bincount(b, weights=low_bg[ok] ** 2, minlength=n_bins)
            yield event[start:stop], high - high_bg, low - low_bg, bin_index

    counted = ratio_over_event_blocks(ion_blocks, n_bins)
    return _derived(
        pair, counted, min_counts, min_numerator, confidence,
        gross=(sums["high"], sums["low"]),
        background=(sums["high_bg"], sums["low_bg"]),
        variance=(sums["high"] + sums["high_var"], sums["low"] + sums["low_var"]),
    )


def _derived(
    pair: ChargeStatePair,
    counted,
    min_counts: float,
    min_numerator: float,
    confidence: float,
    gross=None,
    background=None,
    variance=None,
) -> ChargeStateRatio:
    """`ChargeStateRatio` from the counts and event errors of `ratio_over_event_blocks`; with a
    background (`_with_background`) also from the gross counts, the background and the variances
    of the net counts. Without one the code is that of before the background, to the bit."""
    if gross is None:
        high = np.asarray(counted.numerator, dtype=np.float64)
        low = np.asarray(counted.denominator, dtype=np.float64)
        high_bg = low_bg = np.zeros(high.shape)
        counts = (high + low >= min_counts) & (low > 0)
        valid = counts & (high >= min_numerator)
    else:
        high, low = gross
        high_bg, low_bg = background
        net_high = np.asarray(counted.numerator, dtype=np.float64)
        net_low = np.asarray(counted.denominator, dtype=np.float64)
        counts = (high + low >= min_counts) & (net_low > 0)
        valid = counts & (high >= min_numerator) & (net_high > 0)
    bound = counts & ~valid
    with np.errstate(divide="ignore", invalid="ignore"):
        denominator = low if gross is None else net_low
        limit = gammaincinv(np.where(bound, high, 0.0) + 1, confidence)
        csr_upper = np.where(bound, limit / np.where(bound, denominator, 1.0), np.nan)
        log10_csr_upper = np.where(bound, np.log10(np.where(bound, csr_upper, 1.0)), np.nan)
        csr = np.where(valid, counted.ratio, np.nan)
        csr_err = np.where(valid, counted.ratio_err, np.nan)
        if gross is None:
            csr_err_poisson = np.where(valid, csr * np.sqrt(1 / high + 1 / low), np.nan)
        else:
            var_high, var_low = variance
            csr_err_poisson = np.where(valid, csr * np.sqrt(var_high / net_high**2 + var_low / net_low**2), np.nan)
        positive = csr > 0
        log10_csr = np.where(positive, np.log10(np.where(positive, csr, 1.0)), np.nan)
        log10_csr_err = np.where(positive, csr_err / (csr * np.log(10)), np.nan)
        log10_csr_err_poisson = np.where(positive, csr_err_poisson / (csr * np.log(10)), np.nan)
    coefficients = csr_coefficients_for(pair.element, pair.n_low)
    if coefficients is None:
        a = b = None
        field = field_err = field_err_poisson = np.full(high.shape, np.nan)
    else:
        a, b = coefficients.a, coefficients.b
        field = field_from_csr(csr, a, b)
        field_err = field_error_from_csr(csr, csr_err, a, b)
        field_err_poisson = field_error_from_csr(csr, csr_err_poisson, a, b)
    field_upper = np.full(high.shape, np.nan) if coefficients is None else field_from_csr(csr_upper, a, b)
    return ChargeStateRatio(
        element=pair.element,
        n_low=pair.n_low,
        isotopes=tuple(pair.isotopes),
        a=a,
        b=b,
        min_counts=min_counts,
        min_numerator=min_numerator,
        confidence=confidence,
        high=high,
        low=low,
        n_events=np.asarray(counted.n_events),
        valid=valid,
        bound=bound,
        high_background=high_bg,
        low_background=low_bg,
        csr_upper=csr_upper,
        log10_csr_upper=log10_csr_upper,
        field_upper=np.atleast_1d(field_upper),
        csr=csr,
        csr_err=csr_err,
        csr_err_poisson=csr_err_poisson,
        log10_csr=log10_csr,
        log10_csr_err=log10_csr_err,
        log10_csr_err_poisson=log10_csr_err_poisson,
        field=field,
        field_err=field_err,
        field_err_poisson=field_err_poisson,
    )


def field_map(
    m_n: np.ndarray,
    event: np.ndarray,
    det_x: np.ndarray,
    det_y: np.ndarray,
    ranges: RrngData,
    pair: ChargeStatePair,
    detector_bin_size: float,
    sequence_bins: int = 1,
    min_counts: float = MIN_COUNTS,
    cancel: threading.Event | None = None,
    *,
    min_numerator: float = MIN_NUMERATOR,
    confidence: float = CONFIDENCE,
    background: SidebandBackground | None = None,
) -> FieldMap:
    """CSR, log10(CSR) and field of `pair` in bins of detector x and y (`detector_bin_size` in mm,
    edges from the smallest to the largest coordinate) and ion sequence (`sequence_bins`), with
    both errors (`charge_state_ratio`). The bins are made from the detector coordinates and the
    order of the ions, not from reconstructed coordinates. A bin counts when both peaks together
    reach `min_counts` (default 100); it gets a value when the higher charge state has
    `min_numerator` ions (default 1), else an upper bound of CSR and F at `confidence` (default
    0.95), marked as such (`ChargeStateRatio.bound`; why the threshold is on the sum is explained
    there). `background` subtracts a local background from sidebands, per bin
    (`SidebandBackground`; default None: none). Blockwise, cancelable through `cancel`.

    The variation over the map means something only where it exceeds the errors; absolute values
    are model values (module docstring)."""
    if detector_bin_size <= 0 or sequence_bins < 1:
        raise ValueError("detector_bin_size must be > 0 and sequence_bins >= 1")
    event = np.asarray(event)
    if not event.size:
        raise ValueError("no ions")
    layout = FieldMap(
        x_edges=_detector_edges(det_x, detector_bin_size),
        y_edges=_detector_edges(det_y, detector_bin_size),
        sequence_bins=sequence_bins,
        first_event=int(event[0]),
        n_events_total=int(event[-1]) - int(event[0]) + 1,
    )

    def bins(start, stop):
        return layout.ion_bin(det_x[start:stop], det_y[start:stop], event[start:stop])

    n_bins = int(np.prod(layout.shape))
    layout.result = charge_state_ratio(
        m_n,
        event,
        ranges,
        pair,
        bins,
        n_bins,
        min_counts,
        cancel,
        min_numerator=min_numerator,
        confidence=confidence,
        background=background,
    )
    return layout


def field_projection_map(
    m_n: np.ndarray,
    event: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    ranges: RrngData,
    pair: ChargeStatePair,
    projection: Projection,
    pixel_size: float,
    min_counts: float = MIN_COUNTS,
    cancel: threading.Event | None = None,
    *,
    keep: Callable[[int, int], np.ndarray] | None = None,
    edges: tuple[np.ndarray, np.ndarray] | None = None,
    min_numerator: float = MIN_NUMERATOR,
    confidence: float = CONFIDENCE,
    background: SidebandBackground | None = None,
) -> ProjectionFieldMap:
    """CSR, log10(CSR) and field of `pair` on the pixels of `projection` (issue #72), from the
    reconstructed coordinates `x`, `y`, `z` (nm): the rules of `field_map` -- a pixel counts with
    `min_counts` ions in both peaks together, summed along the direction of view; a value where
    the higher charge state has `min_numerator`, else an upper bound; errors over events; a
    background if given --, only the bins are pixels of `pixel_size` nm. The grid is that of
    every ion (`projection_edges`, or `edges` if given: the same for every pair), the one the PME
    map of that size has. `keep(start, stop)`, if given, is the boolean mask of the ions of a block
    that count (an event selection); the others are in no pixel."""
    if pixel_size <= 0:
        raise ValueError("pixel_size must be > 0")
    event = np.asarray(event)
    if not event.size:
        raise ValueError("no ions")
    if edges is None:
        edges = projection_edges(x, y, z, pixel_size, projection, cancel=cancel)
    layout = ProjectionFieldMap(projection, edges[0], edges[1])
    columns = projection.columns(x, y, z)

    def bins(start, stop):
        flat = layout.ion_bin(*columns(start, stop))
        if keep is not None:
            flat[~keep(start, stop)] = -1
        return flat

    layout.result = charge_state_ratio(
        m_n, event, ranges, pair, bins, int(np.prod(layout.shape)), min_counts, cancel,
        min_numerator=min_numerator, confidence=confidence, background=background,
    )  # fmt: skip
    return layout


# --- frozen from analysis.composition (its result classes are the package's) ---


def _blocks(species_index: np.ndarray, event: np.ndarray | None) -> list[tuple[int, int]]:
    """`(start, stop)` ion ranges: whole events in order (`event_blocks`), or everything at once
    when `event` is not in order; without `event` (counting only) plain blocks of ions."""
    n = species_index.size
    if event is None:
        return [(k, min(k + EVENT_BLOCK, n)) for k in range(0, n, EVENT_BLOCK)]
    if not events_in_order(event):
        return [(0, n)]
    return list(event_blocks(event, EVENT_BLOCK))


def _count(blocks, species_index: np.ndarray, value: int) -> int:
    return sum(int(np.count_nonzero(species_index[a:b] == value)) for a, b in blocks)


def _count_assigned(blocks, species_index: np.ndarray) -> int:
    return sum(int(np.count_nonzero(species_index[a:b] >= 0)) for a, b in blocks)


def _assigned_ion_counts(blocks, species_index: np.ndarray, n_species: int) -> np.ndarray:
    """`np.bincount(species_index[assigned], minlength=n_species).astype(np.int64)`, by blocks."""
    counts = np.zeros(n_species, dtype=np.int64)
    for a, b in blocks:
        block = species_index[a:b]
        found = np.bincount(block[block >= 0], minlength=n_species).astype(np.int64)
        if found.size > counts.size:
            counts = np.concatenate([counts, np.zeros(found.size - counts.size, np.int64)])
        counts[: found.size] += found
    return counts


def molecular_ion_fraction(
    species_index: np.ndarray, n_atoms: np.ndarray, *, event: np.ndarray
) -> MolecularIonFraction:
    """Compute PMI from per-ion species indices and per-species atom counts.

    `species_index` is per-ion, as returned by
    `lime_apt.io.rrng.assign_species`: -1 for unranged ions, -2 for ions
    ambiguously covered by ranges of more than one species
    (`on_overlap="mark"`), and a valid index into `n_atoms` otherwise.
    `n_atoms` is per-species, as in `lime_apt.io.rrng.RrngData.n_atoms`.

    PMI is the fraction of ranged ions whose species is molecular (more
    than one atom) rather than monatomic. If there are no ranged ions,
    `fraction` and `fraction_err` are NaN. `event` is the per-ion event
    index; see `MolecularIonFraction` for how the errors use it.
    """
    species_index = np.asarray(species_index)
    n_atoms = np.asarray(n_atoms)
    event = np.asarray(event)
    blocks = _blocks(species_index, event)

    n_unranged = _count(blocks, species_index, -1)
    n_ambiguous = _count(blocks, species_index, -2)
    n_assigned = _count_assigned(blocks, species_index)

    def molecular_blocks():
        """Per block: the ranged ions' events and whether their species is molecular."""
        for a, b in blocks:
            block = species_index[a:b]
            assigned = block >= 0
            yield event[a:b][assigned], n_atoms[block[assigned]] > 1, None, None

    n_molecular = sum(int(np.count_nonzero(molecular)) for _, molecular, _, _ in molecular_blocks())
    over_events = ratio_over_event_blocks(molecular_blocks)
    n_molecular_err = float(over_events.numerator_err[0])

    if n_assigned > 0:
        fraction = n_molecular / n_assigned
        fraction_err = float(over_events.ratio_err[0])
    else:
        fraction = float("nan")
        fraction_err = float("nan")

    return MolecularIonFraction(
        fraction=fraction,
        fraction_err=fraction_err,
        n_molecular=n_molecular,
        n_molecular_err=n_molecular_err,
        n_assigned=n_assigned,
        n_unranged=n_unranged,
        n_ambiguous=n_ambiguous,
    )


def mean_fragment_size(
    species_index: np.ndarray, n_atoms: np.ndarray, *, event: np.ndarray
) -> MeanFragmentSize:
    """Compute the mean atoms-per-ion from per-ion species indices and per-species atom counts.

    `species_index` is per-ion, as returned by
    `lime_apt.io.rrng.assign_species`: -1 for unranged ions, -2 for
    ions ambiguously covered by ranges of more than one species
    (`on_overlap="mark"`), and a valid index into `n_atoms` otherwise.
    `n_atoms` is per-species, as in `lime_apt.io.rrng.RrngData.n_atoms`.

    The result is the mean over ranged ions of the number of atoms in
    each ion's species: `sum(n_atoms[species]) / n_assigned`. See
    `MeanFragmentSize` for the fields, the denominator convention shared
    with `molecular_ion_fraction`, and how `mean_err` is taken over events
    (`event`, the per-ion event index).
    """
    species_index = np.asarray(species_index)
    n_atoms = np.asarray(n_atoms)
    event = np.asarray(event)
    blocks = _blocks(species_index, event)

    n_unranged = _count(blocks, species_index, -1)
    n_ambiguous = _count(blocks, species_index, -2)
    n_assigned = _count_assigned(blocks, species_index)

    def atom_blocks():
        """Per block: the ranged ions' events and the atoms of their species."""
        for a, b in blocks:
            block = species_index[a:b]
            assigned = block >= 0
            yield event[a:b][assigned], n_atoms[block[assigned]], None, None

    tally: dict[int, int] = {}
    total = None
    for _, atoms, _, _ in atom_blocks():
        values, counts = np.unique(atoms, return_counts=True)
        for v, c in zip(values, counts, strict=True):
            tally[int(v)] = tally.get(int(v), 0) + int(c)
        block_total = np.sum(atoms)
        total = block_total if total is None else total + block_total
    distribution = {v: tally[v] for v in sorted(tally)}

    if n_assigned > 0:
        mean = float(total / n_assigned)
    else:
        mean = float("nan")

    mean_err = float(ratio_over_event_blocks(atom_blocks).ratio_err[0])

    return MeanFragmentSize(
        mean=mean,
        mean_err=mean_err,
        n_assigned=n_assigned,
        distribution=distribution,
        n_unranged=n_unranged,
        n_ambiguous=n_ambiguous,
    )


def atomic_composition(
    species_index: np.ndarray,
    species_composition: list[tuple[tuple[str, int], ...]],
    *,
    event: np.ndarray,
) -> AtomicComposition:
    """Compute the sample's atom-percent composition per element.

    `species_index` is per-ion, as returned by
    `lime_apt.io.rrng.assign_species`: -1 for unranged ions, -2 for ions
    ambiguously covered by ranges of more than one species
    (`on_overlap="mark"`), and a valid index otherwise. `species_composition`
    is per-species, as in `lime_apt.io.rrng.RrngData.species_composition`:
    for species `s`, a tuple of `(element, count)` pairs giving that
    species' formula.

    Each ranged ion contributes the atoms of its species to that
    element's tally; the denominator (`n_atoms_total`) is the total number
    of atoms tallied this way, not the number of ions — a dataset with many
    polyatomic ions counts more atoms than ions. See `AtomicComposition`
    for the fields and how `atom_fraction_err` is taken over events
    (`event`, the per-ion event index).
    """
    species_index = np.asarray(species_index)
    event = np.asarray(event)
    n_species = len(species_composition)
    blocks = _blocks(species_index, event)

    element_names: list[str] = sorted(
        {element for composition in species_composition for element, _ in composition}
    )
    element_position = {element: i for i, element in enumerate(element_names)}

    n_assigned = _count_assigned(blocks, species_index)

    ion_counts = _assigned_ion_counts(blocks, species_index, n_species)
    ion_counts = ion_counts[:n_species]

    atom_counts = np.zeros(len(element_names), dtype=np.int64)
    for species, ion_count in enumerate(ion_counts):
        if ion_count == 0:
            continue
        for element, count in species_composition[species]:
            atom_counts[element_position[element]] += int(ion_count) * count

    n_atoms_total = int(np.sum(atom_counts))

    if n_atoms_total > 0:
        atom_fraction = atom_counts / n_atoms_total
        # Per species: atoms of each element, and all atoms; per ranged ion by lookup.
        element_atoms = np.zeros((n_species, len(element_names)))
        for species, composition in enumerate(species_composition):
            for element, count in composition:
                element_atoms[species, element_position[element]] += count
        atoms_per_species = element_atoms.sum(axis=1)

        def element_blocks(k):
            """Per block: the ranged ions' events, their atoms of element `k`, all their atoms."""
            for a, b in blocks:
                block = species_index[a:b]
                assigned_species = block[block >= 0]
                yield (
                    event[a:b][block >= 0],
                    element_atoms[assigned_species, k],
                    atoms_per_species[assigned_species],
                    None,
                )

        atom_fraction_err = np.array(
            [
                ratio_over_event_blocks(lambda k=k: element_blocks(k)).ratio_err[0]
                for k in range(len(element_names))
            ]
        )
    else:
        atom_fraction = np.zeros(len(element_names))
        atom_fraction_err = np.full(len(element_names), float("nan"))

    return AtomicComposition(
        element_names=element_names,
        atom_counts=atom_counts,
        atom_fraction=atom_fraction,
        atom_fraction_err=atom_fraction_err,
        n_assigned=n_assigned,
        n_atoms_total=n_atoms_total,
    )
