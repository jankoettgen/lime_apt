"""Diagnosis: are large bursts written as two events in consecutive pulses?

On some LEAP 5000 XS datasets the event in the pulse directly after an
event of eight or more hits continues the flight times of that event: all its hits are later
than the last hit of the event before, and it often starts within tens of nanoseconds of it.
Two pulses know nothing of each other's flight times, so such a pair is one burst that the
acquisition wrote as two events, with the same time base; the pulse gap of 1 between them is
then not a pulse.
`split_event_diagnosis` measures this on any dataset. It only diagnoses: it joins no events, and
no other analysis uses its result.

Per class of the multiplicity of the event before ("predecessor"):

- how often the next pulse has an event at all (`pslep == 1` on the first ion of the next event);
- for those pairs the difference `first hit of the following event - last hit of the
  predecessor` (flight times, ns): its histogram, the share of pairs in which the following event
  is entirely later (difference > 0), the share that starts within `window_ns` after the
  predecessor (0 <= difference < `window_ns`), and the share that starts within `window_ns`
  before its end (-`window_ns` <= difference < 0);
- the same for two controls. "Shuffled": the same predecessors, each with the following event of
  another predecessor of the class, taken from the same block of consecutive events (the flight
  time of a given ion drifts with the voltage over a measurement, so partners come from nearby);
  repeated `mixes` times and averaged. "Later": events that follow 2 to 10 pulses after the
  predecessor, which no splitting of a record can produce;
- the excess of the share within `window_ns` over the shuffled control (per block: pairs within
  the window minus the control's mean number there, summed and divided by the pairs; equal to
  `within - within_shuffled` when every pair has a control partner). Pairs of two independent
  events fall into that window as often as the control does, so the excess is a lower bound on
  the share of following events that are the second part of a split burst (a second part may also
  start later than `window_ns`, and the shuffled control is itself raised by the split bursts:
  its following events include the second parts, which start late). Its error is taken over the
  blocks of events.

How to read it. A split burst shows as an excess after the end of the predecessor together with
a deficit before it: the second part starts where the first ends. An excess on both sides is
something else: the same kind of ion in two pulses has the same flight time, so events of small
multiplicity that follow each other show it without any splitting (and where one kind of ion
follows itself less often than chance, the excess is negative). A positive excess alone is
therefore no proof; the excess after with the deficit before is.

And per multiplicity the share of late ions (flight time above the 90 % quantile of all ions):
the first part of a split burst lacks them.

Not affected by the detection efficiency; nothing here uses it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from lime_apt.core.pairs import event_starts

# Classes of the predecessor's multiplicity: (lowest, highest), highest None = no upper end.
DEFAULT_CLASSES: tuple[tuple[int, int | None], ...] = ((1, 1), (2, 4), (5, 7), (8, 8), (9, 9), (10, None))
DEFAULT_WINDOW_NS = 50.0
# "Later" control: following events this many pulses after the predecessor.
LATER_PULSES = (2, 10)
# The late-ion threshold is the 90 % quantile of the flight time of all ions, taken on every
# k-th ion so that at most about this many enter (a quantile over 100 million values would copy
# them all; the threshold does not need it).
LATE_QUANTILE = 0.90
QUANTILE_SAMPLE = 2_000_000


@dataclass
class SplitEventDiagnosis:
    """Result of `split_event_diagnosis`; arrays with one entry (or row) per predecessor class.

    `class_low`/`class_high`: the classes (`class_high` -1 = no upper end). `n_predecessors`:
    events of the class that have a following event in the file. `next_pulse_fraction`: share of
    them whose following event is in the next pulse; `n_pairs` such pairs, `n_pairs_later` pairs
    2 to 10 pulses apart, `n_pairs_shuffled` pairs that had a partner for the shuffled control (a
    pair alone in its block has none).

    `histogram`, `histogram_shuffled`, `histogram_later`: pairs per bin of the difference, bins
    `bin_edges` (ns, lower edge included); the shuffled one is the mean over the mixes.
    `entirely_later*` and `within*`: the two shares, for the measured pairs (with error), the
    shuffled control and the later control. `before`, `before_shuffled`: the share that starts
    within the window before the end of the predecessor, measured and shuffled. `excess`, `excess_err`: the excess of `within` over
    the shuffled control and its error over blocks. All errors are standard errors over the blocks of events; NaN
    where fewer than two blocks have pairs.

    `multiplicities`, `late_fraction`, `late_fraction_err`: share of ions later than
    `late_threshold_ns`, per event multiplicity, with the error over events.
    """

    class_low: np.ndarray
    class_high: np.ndarray
    window_ns: float
    mixes: int
    seed: int
    n_blocks: int
    n_predecessors: np.ndarray
    next_pulse_fraction: np.ndarray
    next_pulse_fraction_err: np.ndarray
    n_pairs: np.ndarray
    n_pairs_shuffled: np.ndarray
    n_pairs_later: np.ndarray
    bin_edges: np.ndarray
    histogram: np.ndarray
    histogram_shuffled: np.ndarray
    histogram_later: np.ndarray
    entirely_later: np.ndarray
    entirely_later_err: np.ndarray
    entirely_later_shuffled: np.ndarray
    entirely_later_later: np.ndarray
    within: np.ndarray
    within_err: np.ndarray
    within_shuffled: np.ndarray
    within_later: np.ndarray
    before: np.ndarray
    before_shuffled: np.ndarray
    excess: np.ndarray
    excess_err: np.ndarray
    late_threshold_ns: float
    multiplicities: np.ndarray
    late_fraction: np.ndarray
    late_fraction_err: np.ndarray


def _ratio_over_blocks(numerator: np.ndarray, denominator: np.ndarray) -> tuple[float, float]:
    """`sum(numerator) / sum(denominator)` over blocks and its standard error (ratio estimator
    over the blocks that have a denominator); NaN without a denominator, error NaN below two."""
    used = denominator > 0
    total = float(denominator[used].sum())
    if total == 0:
        return float("nan"), float("nan")
    ratio = float(numerator[used].sum()) / total
    n = int(used.sum())
    if n < 2:
        return ratio, float("nan")
    residual = numerator[used] - ratio * denominator[used]
    return ratio, float(np.sqrt(n / (n - 1) * np.sum(residual**2)) / total)


def _histogram(difference: np.ndarray, lowest: float, bin_width: float, n_bins: int) -> np.ndarray:
    index = np.floor((difference - lowest) / bin_width).astype(np.int64)
    inside = (index >= 0) & (index < n_bins)
    return np.bincount(index[inside], minlength=n_bins).astype(np.float64)


def _shuffled_partner(group: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """For every pair the index of another pair of the same group, or -1 if it is alone there.

    The pairs of a group are put in the order of their random `keys`; each gets the next one in
    that order as partner, the last one the first: a random cycle, so no pair is its own partner.
    """
    order = np.lexsort((keys, group))
    sorted_group = group[order]
    first_of_group = np.r_[True, sorted_group[1:] != sorted_group[:-1]]
    group_start = np.flatnonzero(first_of_group)
    group_size = np.diff(np.r_[group_start, order.size])
    start_of = np.repeat(group_start, group_size)
    size_of = np.repeat(group_size, group_size)
    position = np.arange(order.size) - start_of
    partner_sorted = order[start_of + (position + 1) % size_of]
    partner = np.empty(order.size, dtype=np.int64)
    partner[order] = np.where(size_of > 1, partner_sorted, -1)
    return partner


def split_event_diagnosis(
    tof: np.ndarray,
    event: np.ndarray,
    pslep: np.ndarray,
    classes: Sequence[tuple[int, int | None]] = DEFAULT_CLASSES,
    window_ns: float = DEFAULT_WINDOW_NS,
    mixes: int = 5,
    seed: int = 0,
    n_blocks: int = 20,
    histogram_range_ns: tuple[float, float] = (-500.0, 500.0),
    bin_width_ns: float = 10.0,
) -> SplitEventDiagnosis:
    """See the module docstring. `tof`, `event`, `pslep` are the per-ion arrays of `read_epos`
    (`pslep` as recorded: on the first ion of each event). The events are cut into `n_blocks`
    blocks of equal numbers of consecutive events, for the shuffled control and for the errors.
    The same `seed` gives the same control.
    """
    if window_ns <= 0:
        raise ValueError(f"window_ns must be > 0, got {window_ns!r}")
    if mixes < 1 or n_blocks < 2:
        raise ValueError("mixes must be >= 1 and n_blocks >= 2")
    for low, high in classes:
        if low < 1 or (high is not None and high < low):
            raise ValueError(f"not a class of multiplicities: {(low, high)!r}")
    lowest, highest = histogram_range_ns
    n_bins = round((highest - lowest) / bin_width_ns)
    if n_bins < 1:
        raise ValueError("histogram_range_ns and bin_width_ns give no bin")

    tof = np.asarray(tof)
    starts, sizes = event_starts(np.asarray(event))
    n_events = starts.size
    first_hit = np.minimum.reduceat(tof, starts).astype(np.float64)
    last_hit = np.maximum.reduceat(tof, starts).astype(np.float64)
    gap = np.asarray(pslep)[starts].astype(np.int64)
    block_of = np.minimum(np.arange(n_events) * n_blocks // max(n_events, 1), n_blocks - 1)

    # A pair is (event e - 1, event e); it is numbered by e and belongs to the block of e.
    follower = np.arange(1, n_events)
    difference = first_hit[1:] - last_hit[:-1]
    predecessor_size = sizes[:-1]
    direct = gap[1:] == 1
    later = (gap[1:] >= LATER_PULSES[0]) & (gap[1:] <= LATER_PULSES[1])
    pair_block = block_of[follower]

    direct_index = np.flatnonzero(direct)
    keys = [np.random.default_rng([seed, mix]).random(direct_index.size) for mix in range(mixes)]

    n_classes = len(classes)
    result = {
        name: np.full(n_classes, np.nan)
        for name in (
            "next_pulse_fraction", "next_pulse_fraction_err", "entirely_later", "entirely_later_err",
            "entirely_later_shuffled", "entirely_later_later", "within", "within_err", "within_shuffled",
            "within_later", "before", "before_shuffled", "excess", "excess_err",
        )
    }  # fmt: skip
    counts = {name: np.zeros(n_classes, dtype=np.int64) for name in ("n_predecessors", "n_pairs", "n_pairs_shuffled", "n_pairs_later")}
    histograms = {name: np.zeros((n_classes, n_bins)) for name in ("histogram", "histogram_shuffled", "histogram_later")}

    def per_block(values: np.ndarray, blocks: np.ndarray) -> np.ndarray:
        return np.bincount(blocks, weights=values, minlength=n_blocks)

    for c, (low, high) in enumerate(classes):
        in_class = (predecessor_size >= low) if high is None else (predecessor_size >= low) & (predecessor_size <= high)
        counts["n_predecessors"][c] = int(in_class.sum())
        result["next_pulse_fraction"][c], result["next_pulse_fraction_err"][c] = _ratio_over_blocks(
            per_block((in_class & direct).astype(float), pair_block), per_block(in_class.astype(float), pair_block)
        )

        selected = in_class[direct_index]  # among the direct pairs
        pairs = direct_index[selected]
        d = difference[pairs]
        blocks = pair_block[pairs]
        counts["n_pairs"][c] = pairs.size
        ones = np.ones(pairs.size)
        pairs_per_block = per_block(ones, blocks)
        is_later = (d > 0).astype(float)
        is_within = ((d >= 0) & (d < window_ns)).astype(float)
        if pairs.size:
            result["before"][c] = float(np.mean((d >= -window_ns) & (d < 0)))
        result["entirely_later"][c], result["entirely_later_err"][c] = _ratio_over_blocks(per_block(is_later, blocks), pairs_per_block)
        result["within"][c], result["within_err"][c] = _ratio_over_blocks(per_block(is_within, blocks), pairs_per_block)
        histograms["histogram"][c] = _histogram(d, lowest, bin_width_ns, n_bins)

        # Shuffled control: predecessor of one pair, following event of another pair of the block.
        shuffled_later = np.zeros(n_blocks)
        shuffled_within = np.zeros(n_blocks)
        shuffled_pairs = np.zeros(n_blocks)
        shuffled_before = 0.0
        for mix in range(mixes):
            partner = _shuffled_partner(blocks, keys[mix][selected])
            has_partner = partner >= 0
            d_shuffled = first_hit[follower[pairs[partner[has_partner]]]] - last_hit[follower[pairs[has_partner]] - 1]
            b = blocks[has_partner]
            shuffled_pairs += per_block(np.ones(b.size), b)
            shuffled_later += per_block((d_shuffled > 0).astype(float), b)
            shuffled_within += per_block(((d_shuffled >= 0) & (d_shuffled < window_ns)).astype(float), b)
            shuffled_before += float(np.sum((d_shuffled >= -window_ns) & (d_shuffled < 0)))
            histograms["histogram_shuffled"][c] += _histogram(d_shuffled, lowest, bin_width_ns, n_bins) / mixes
        counts["n_pairs_shuffled"][c] = round(shuffled_pairs.sum() / mixes)
        result["entirely_later_shuffled"][c] = _ratio_over_blocks(shuffled_later, shuffled_pairs)[0]
        result["within_shuffled"][c] = _ratio_over_blocks(shuffled_within, shuffled_pairs)[0]
        if shuffled_pairs.sum() > 0:
            result["before_shuffled"][c] = shuffled_before / float(shuffled_pairs.sum())
        # Excess: pairs within the window minus what the control has there (mean over the mixes),
        # per pair, over the blocks that have a control (a pair alone in its block has none).
        usable = shuffled_pairs > 0
        excess_numerator = np.where(usable, per_block(is_within, blocks) - shuffled_within / mixes, 0.0)
        result["excess"][c], result["excess_err"][c] = _ratio_over_blocks(excess_numerator, np.where(usable, pairs_per_block, 0.0))

        # Later control: following events 2 to 10 pulses after the predecessor.
        d_later = difference[in_class & later]
        counts["n_pairs_later"][c] = d_later.size
        if d_later.size:
            result["entirely_later_later"][c] = float(np.mean(d_later > 0))
            result["within_later"][c] = float(np.mean((d_later >= 0) & (d_later < window_ns)))
        histograms["histogram_later"][c] = _histogram(d_later, lowest, bin_width_ns, n_bins)

    # Late ions per multiplicity, error over events (ratio estimator, docs/user_guide.md#statistics-local): the
    # ions of an event of multiplicity m number m, so sum((z - p m)^2) = sum(z^2) - 2 p m sum(z)
    # + p^2 m^2 n with z the late ions of an event.
    step = max(1, tof.size // QUANTILE_SAMPLE)
    threshold = float(np.quantile(tof[::step], LATE_QUANTILE))
    late_per_event = np.add.reduceat((tof > threshold).astype(np.float64), starts)
    multiplicities = np.unique(sizes)
    n_m = np.bincount(sizes, minlength=int(multiplicities.max()) + 1)[multiplicities].astype(np.float64)
    sum_z = np.bincount(sizes, weights=late_per_event)[multiplicities]
    sum_z2 = np.bincount(sizes, weights=late_per_event**2)[multiplicities]
    ions = multiplicities * n_m
    fraction = sum_z / ions
    squares = sum_z2 - 2 * fraction * multiplicities * sum_z + fraction**2 * multiplicities**2 * n_m
    with np.errstate(invalid="ignore", divide="ignore"):
        fraction_err = np.where(n_m > 1, np.sqrt(n_m / (n_m - 1) * np.clip(squares, 0.0, None)) / ions, np.nan)

    return SplitEventDiagnosis(
        class_low=np.array([low for low, _ in classes], dtype=np.int64),
        class_high=np.array([-1 if high is None else high for _, high in classes], dtype=np.int64),
        window_ns=float(window_ns),
        mixes=int(mixes),
        seed=int(seed),
        n_blocks=int(n_blocks),
        bin_edges=lowest + bin_width_ns * np.arange(n_bins + 1),
        late_threshold_ns=threshold,
        multiplicities=multiplicities,
        late_fraction=fraction,
        late_fraction_err=fraction_err,
        **counts,
        **histograms,
        **result,
    )
