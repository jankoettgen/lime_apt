"""Detector-plane pair correlation and dead-time analysis.

Two ways of looking at how close together the ions of one multiple event land on the
detector (issue #34):

- `pair_correlation`: g(r) against an *event-mixing* control -- ions of the same multiple
  event versus randomly chosen ions of a different event of the same multiplicity from
  shortly before or after. A LIME method; the legacy application has no equivalent.
- `multiples_vs_successive_singles`: the distance distribution within multiple events
  next to that between directly successive single events. The latter corresponds to
  EPOSA's `plot 'SuccessiveDistance'` (legacy MATLAB application), detector space only.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from lime_apt.core.histogram import histogramdd_in_blocks
from lime_apt.core.pairs import (
    CONTROL_BLOCK,
    CONTROL_MIXES,
    EventMixingControl,
    event_starts,
    pair_thread_count,
)


def pairs_in_multiplicity_range(
    event: np.ndarray, i: np.ndarray, j: np.ndarray, multiplicity_range: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """The pairs `(i, j)` that belong to an event whose multiplicity lies in `multiplicity_range`
    (inclusive `(lowest, highest)`), in their original order.

    A pair's multiplicity is that of its event: `event_pairs` only joins ions of one event.
    Nothing but the pairs is selected; the events themselves (and hence the
    multiple event window of the event-mixing control) are untouched.
    """
    low, high = multiplicity_range
    if low > high:
        raise ValueError(f"multiplicity range {low}..{high} is empty")
    event = np.asarray(event)
    i = np.asarray(i)
    j = np.asarray(j)
    _, sizes = event_starts(event)
    keep = (sizes[event[i]] >= low) & (sizes[event[i]] <= high)
    return i[keep], j[keep]


@dataclass
class PairCorrelation:
    """Detector-plane pair correlation function g(r) for one set of pairs.

    `bin_edges`, `real_hist` and `control_hist` come straight from `np.histogram` (raw
    counts, not densities) on the same bins; `g` and `g_err` are derived from them (see
    `pair_correlation`). `control_hist` accumulates all `CONTROL_MIXES` mixes.
    `n_events_without_partner` counts the multiple events that had no other event of the
    same multiplicity within the window; they are excluded from both histograms, and
    `n_pairs_excluded` is the number of real pairs they would have contributed. Both
    refer to the events within `multiplicity_range` (None: all multiple events).
    """

    bin_edges: np.ndarray
    g: np.ndarray
    g_err: np.ndarray
    real_hist: np.ndarray
    control_hist: np.ndarray
    n_events_without_partner: int
    n_pairs_excluded: int
    multiplicity_range: tuple[int, int] | None = None


def pair_correlation(
    det_x: np.ndarray,
    det_y: np.ndarray,
    event: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    bins,
    window: int = 100,
    seed: int = 0,
    mixes: int = CONTROL_MIXES,
    multiplicity_range: tuple[int, int] | None = None,
    cancel: threading.Event | None = None,
    *,
    block_size: int | None = None,
    n_threads: int | None = None,
) -> PairCorrelation:
    """Detector-plane pair correlation function g(r) for the real pairs `(i, j)`, against an
    event-mixing control.

    The raw distance distribution of ion pairs within an event reflects the detector's own
    hit-density profile (illuminated area, efficiency map, beam position) as much as any
    genuine correlation. g(r) divides it by a control distribution that shares that profile
    but not the correlation: a randomly chosen ion of each event is paired with a randomly
    chosen ion of another multiple event of the same multiplicity, drawn from the `window`
    multiple events before and after it (`event_mixing_control_pairs`, which also explains
    why the positions are random). Matching the multiplicity keeps the
    control's population the same as the real pairs' (no ions of single events, the same mix of
    event sizes); keeping the partner close in time keeps drift of the hit position over a
    long acquisition out of the control. This is repeated `mixes` times with newly drawn
    partners and ions, and the control histograms summed.

    `g = (real_hist / N_real) / (control_hist / N_control)`, with `N` the total counts in
    the bins. `g == 1` means the ions of one event are arranged no differently from those of
    unrelated neighboring events; `g > 1` at small r means ions of one event preferentially
    land close together. `g < 1` at the smallest r is a deficit of close pairs, which this
    function cannot attribute: the detector's dead time (two ions arriving close together in
    space and time are not both registered) is one possible cause, not the only one. On a
    metallic alloy dataset the deficit at the smallest distances was not dead time: it sat at a
    time-of-flight difference where the detector registers pairs down to distance 0, and came mostly from
    where the ions originate (the same ring appears for single hits of successive pulses). See
    docs/user_guide.md#pair-correlation-method. `g_err` propagates the
    Poisson error of both histograms, `g * sqrt(1/real_hist + 1/control_hist)`; bins with no
    control counts get `g = g_err = NaN`.

    `det_x`/`det_y`/`event` are the full per-ion arrays; `i`/`j` are the real pair index
    arrays (e.g. from `lime_apt.core.pairs.event_pairs`), `i[k] < j[k]` within one event.
    `bins` is passed to `np.histogram` (a bin count or explicit edges). An event with no
    partner of its multiplicity within the window is excluded from *both* histograms -- its
    real pairs too -- so the real and control distributions have exactly the same mix of
    multiplicities; `n_events_without_partner`/`n_pairs_excluded` report what was left out.

    `multiplicity_range = (low, high)` keeps only the real pairs of events with `low <= mult
    <= high` (`pairs_in_multiplicity_range`); `None` keeps all. The control partner has the
    same multiplicity as its event, so control pairs come from the same range too. The
    window still counts *all* multiple events, so the time span it covers does not depend
    on the range; the exclusion counts refer to the selected events only. With the full
    range the result is identical to `None`.

    Memory: real and control pairs are walked in blocks of `block_size` pairs (None: the
    default of `EventMixingControl`, `CONTROL_BLOCK`), each histogrammed and dropped at once, so beyond the
    real pairs' own index arrays the peak is a fixed block per thread, whatever the number of pairs
    or mixes. The blocks are counted on `n_threads` threads (None: from the free memory,
    `lime_apt.core.pairs.pair_thread_count`) and added in block order; the random numbers are
    drawn on the calling thread, in the same order as on one (`EventMixingControl.count_mixes`,
    issue #68). The result does not depend on either.

    `cancel` is a `threading.Event`; when it is set, the next block of real or control pairs
    raises `Cancelled` (`lime_apt.core.pairs`) and there is no result. It changes nothing else:
    the result is bit-identical with or without it.
    """
    det_x = np.asarray(det_x)
    det_y = np.asarray(det_y)
    event = np.asarray(event)
    i = np.asarray(i)
    j = np.asarray(j)
    if multiplicity_range is not None:
        i, j = pairs_in_multiplicity_range(event, i, j, multiplicity_range)

    def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.hypot(det_x[a] - det_x[b], det_y[a] - det_y[b])

    rng = np.random.default_rng(seed)
    blocks = {} if block_size is None else {"block_size": block_size}
    control = EventMixingControl(event, i, j, window, rng, cancel=cancel, **blocks)
    if n_threads is None:
        n_threads = pair_thread_count(i.size, control.block_size, purpose="pair correlation")

    # `np.histogram` with a bin count takes its range from the data. To histogram in blocks the
    # edges are fixed first, from the extremes of the distances of the used real pairs, through
    # the very call `np.histogram` makes (`np.histogram_bin_edges`). Explicit edges (the views
    # pass them) pass through that call whatever the data, so for them the pass over the real
    # pairs for the extremes is left out (issue #68).
    no_distances = distance(i[:0], j[:0])
    if np.ndim(bins) == 1:
        bin_edges = np.histogram_bin_edges(no_distances, bins=bins)
    else:
        lowest = highest = None
        for i_used, j_used in control.real_blocks():
            d = distance(i_used, j_used)
            if d.size:
                block_lo, block_hi = d.min(), d.max()
                lowest = block_lo if lowest is None else min(lowest, block_lo)
                highest = block_hi if highest is None else max(highest, block_hi)
        extremes = np.array([] if lowest is None else [lowest, highest], dtype=no_distances.dtype)
        bin_edges = np.histogram_bin_edges(extremes, bins=bins)

    def count(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.histogram(distance(a, b), bins=bin_edges)[0]

    real_hist = np.zeros(bin_edges.size - 1, dtype=np.int64)
    for counted in control.count_real(count, n_threads):
        real_hist += counted
    control_hist = np.zeros(bin_edges.size - 1, dtype=np.int64)
    for mix_counts in control.count_mixes(count, mixes, n_threads):
        for counted in mix_counts:
            control_hist += counted

    total_real = real_hist.sum()
    total_control = control_hist.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(
            control_hist > 0,
            (real_hist * total_control) / (control_hist * total_real),
            np.nan,
        )
        g_err = g * np.sqrt(1.0 / real_hist + 1.0 / control_hist)

    return PairCorrelation(
        bin_edges=bin_edges,
        g=g,
        g_err=g_err,
        real_hist=real_hist,
        control_hist=control_hist,
        n_events_without_partner=control.n_without_partner,
        n_pairs_excluded=int(i.size - control.n_real),
        multiplicity_range=multiplicity_range,
    )


@dataclass
class MultiplesVsSuccessiveSingles:
    """Two detector-plane distance distributions on the same bins, each normalized to area 1.

    `multiple_density`: all ion pairs within multiple events (`n_multiple_pairs` pairs).
    `single_density`: pairs of directly successive single events at most
    `max_pulse_gap` pulses apart (`n_single_pairs` pairs). A density is all NaN if it has
    no pairs.
    """

    bin_edges: np.ndarray
    multiple_density: np.ndarray
    single_density: np.ndarray
    n_multiple_pairs: int
    n_single_pairs: int
    max_pulse_gap: int
    multiplicity_range: tuple[int, int] | None = None


FORWARD_FILLED_PSLEP = (
    "raw_pslep must be the raw pslep field (nonzero only on an event's first ion), not a forward-filled copy"
)


def _later_ions_nonzero(raw_pslep: np.ndarray, starts: np.ndarray, lo: int = 0, hi: int | None = None) -> bool:
    """Whether an ion of `lo:hi` (None: to the end) that is not the first ion of its event has a
    nonzero `raw_pslep`; `starts` are the events' first ions within `lo:hi`. A block of whole
    events gives the answer for its ions alone (`analysis.succession` asks block by block)."""
    hi = raw_pslep.size if hi is None else hi
    later_ion = np.ones(hi - lo, dtype=bool)
    later_ion[starts - lo] = False
    return bool(np.any(raw_pslep[lo:hi][later_ion] != 0))


def _require_raw_pslep(raw_pslep: np.ndarray, starts: np.ndarray) -> None:
    """Reject a forward-filled `pslep`.

    The raw field is nonzero only on an event's first ion (CONTRIBUTING.md, "Code conventions"); the forward-filled variant used for binning ions by pulse gap
    (`analysis.correlation._forward_fill_first_ion`) repeats that value on every later ion
    of a multiple event. Only the raw one gives each event's gap to its predecessor
    unambiguously, so the forward-filled one is refused here rather than silently
    accepted -- with multiple events present it always has a nonzero later ion.
    """
    if _later_ions_nonzero(raw_pslep, starts):
        raise ValueError(FORWARD_FILLED_PSLEP)


def successive_single_pairs(
    event: np.ndarray, raw_pslep: np.ndarray, max_pulse_gap: int
) -> tuple[np.ndarray, np.ndarray]:
    """Ion index pairs `(a, b)` of directly successive single events at most
    `max_pulse_gap` pulses apart.

    Events `e` and `e + 1` form a pair when both are single events and the raw pslep of
    `e + 1` is at most `max_pulse_gap`. "Directly successive" means consecutive in event
    order, so no multiple event can lie between them. The last event has no successor.

    pslep convention (checked on a dataset of 2.9 million events: the raw pslep of
    an event's first ion is 0 only on the very first event of the file, which has no
    predecessor, and at least 1 everywhere else; see docs/user_guide.md#pulse-statistics-pslep):
    pslep counts pulses since the previous event, so events in directly consecutive pulses
    have pslep = 1. `max_pulse_gap = N` corresponds to the legacy application's
    `nulls <= N` (`nulls` is the same raw field there).
    """
    event = np.asarray(event)
    raw_pslep = np.asarray(raw_pslep)
    starts, sizes = event_starts(event)
    _require_raw_pslep(raw_pslep, starts)
    single = sizes == 1
    pair = single[:-1] & single[1:] & (raw_pslep[starts[1:]] <= max_pulse_gap)
    e = np.flatnonzero(pair)
    return starts[e], starts[e + 1]


def multiples_vs_successive_singles(
    det_x: np.ndarray,
    det_y: np.ndarray,
    event: np.ndarray,
    raw_pslep: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    bins,
    max_pulse_gap: int,
    multiplicity_range: tuple[int, int] | None = None,
) -> MultiplesVsSuccessiveSingles:
    """Distances within multiple events next to distances between successive single hits.

    Curve A: the real pairs `(i, j)` (e.g. from `lime_apt.core.pairs.event_pairs`). Curve B:
    `successive_single_pairs`. Both are histogrammed on the same `bins` and normalized to
    area 1, so their shapes compare directly regardless of how many pairs each has. If
    successive single hits already land close together, evaporation proceeds locally from
    site to site, and closeness within multiple events alone is no evidence of correlation.

    `multiplicity_range = (low, high)` restricts curve A to the pairs of events with
    `low <= mult <= high`; curve B (single hits) is unaffected. `None` keeps all.

    `raw_pslep` must be the raw field; a forward-filled one raises `ValueError`.
    """
    det_x = np.asarray(det_x)
    det_y = np.asarray(det_y)
    i = np.asarray(i)
    j = np.asarray(j)
    if multiplicity_range is not None:
        i, j = pairs_in_multiplicity_range(event, i, j, multiplicity_range)
    a, b = successive_single_pairs(event, raw_pslep, max_pulse_gap)

    def density(p: np.ndarray, q: np.ndarray, edges) -> tuple[np.ndarray, np.ndarray]:
        d = np.hypot(det_x[p] - det_x[q], det_y[p] - det_y[q])
        counts, edges = np.histogram(d, bins=edges)
        total = counts.sum()
        widths = np.diff(edges)
        with np.errstate(divide="ignore", invalid="ignore"):
            dens = counts / (total * widths) if total else np.full(counts.size, np.nan)
        return dens, edges

    multiple_density, bin_edges = density(i, j, bins)
    single_density, _ = density(a, b, bin_edges)
    return MultiplesVsSuccessiveSingles(
        bin_edges=bin_edges,
        multiple_density=multiple_density,
        single_density=single_density,
        n_multiple_pairs=int(i.size),
        n_single_pairs=int(a.size),
        max_pulse_gap=int(max_pulse_gap),
        multiplicity_range=multiplicity_range,
    )


@dataclass
class DeadTimeHistogram:
    """2D histogram of detector pair distance against time-of-flight difference.

    `counts[a, b]` is the number of pairs with distance in bin `a` of
    `distance_edges` and `tof[j] - tof[i]` in bin `b` of `tof_edges`, from
    `np.histogram2d`.
    """

    distance_edges: np.ndarray
    tof_edges: np.ndarray
    counts: np.ndarray


def dead_time_histogram(
    det_x: np.ndarray,
    det_y: np.ndarray,
    tof: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    distance_bins,
    tof_bins,
    mult: np.ndarray | None = None,
    multiplicity: int | None = None,
    multiplicity_range: tuple[int, int] | None = None,
) -> DeadTimeHistogram:
    """Detector distance vs. time-of-flight difference for the pairs `(i, j)`.

    Corresponds to mode 3 ("radial pair distance vs. dTOF") of EPOSA's
    `plot 'DeadTime'` (legacy MATLAB application). The legacy plot mislabels
    its distance axis as cm when the underlying data — and this
    function's `distance_edges` — are in mm; that mislabeling is not
    reproduced here.

    `det_x`/`det_y`/`tof` are the full per-ion arrays; `i`/`j` are pair
    index arrays (e.g. from `lime_apt.core.pairs.event_pairs`).
    Distance is `hypot(det_x[i]-det_x[j], det_y[i]-det_y[j])` in mm; the
    time-of-flight difference is the signed `tof[j] - tof[i]`, not its
    absolute value, so an asymmetric dead-time recovery curve stays
    visible rather than being folded onto itself. `distance_bins`/
    `tof_bins` are passed straight through to `np.histogram2d`'s `bins`
    (an int bin count or explicit edges) for the respective axis.

    If `multiplicity` is given, only pairs from events of that multiplicity
    are used; `mult` (the per-ion multiplicity array) is then required.
    `multiplicity_range = (low, high)` does the same for all multiplicities `low <= m <= high`
    (inclusive); `(m, m)` gives exactly the result of `multiplicity=m`. The two are mutually
    exclusive. Neither given: all pairs.
    """
    if multiplicity is not None and multiplicity_range is not None:
        raise ValueError("give multiplicity or multiplicity_range, not both")
    if multiplicity is not None:
        multiplicity_range = (multiplicity, multiplicity)
    det_x = np.asarray(det_x)
    det_y = np.asarray(det_y)
    tof = np.asarray(tof)
    i = np.asarray(i)
    j = np.asarray(j)

    if multiplicity_range is not None:
        if mult is None:
            raise ValueError("mult is required when multiplicity is given")
        low, high = multiplicity_range
        if low > high:
            raise ValueError(f"multiplicity range {low}..{high} is empty")
        mult = np.asarray(mult)

    def blocks():
        for start in range(0, i.size, CONTROL_BLOCK):
            a = i[start : start + CONTROL_BLOCK]
            b = j[start : start + CONTROL_BLOCK]
            if multiplicity_range is not None:
                selected = (mult[a] >= low) & (mult[a] <= high)
                a, b = a[selected], b[selected]
            yield np.hypot(det_x[a] - det_x[b], det_y[a] - det_y[b]), tof[b] - tof[a]

    # In blocks of pairs (issue #51): over all pairs at once, `np.histogram2d`'s stacked sample
    # and index arrays took 3.9 GiB for 65 million ions; the counts and edges are the same.
    counts, (distance_edges, tof_edges) = histogramdd_in_blocks(blocks, [distance_bins, tof_bins])

    return DeadTimeHistogram(
        distance_edges=distance_edges, tof_edges=tof_edges, counts=counts
    )
