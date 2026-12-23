"""Electric field at the specimen surface from charge state ratios (issue #47).

After Tegg, Stephenson, Cairney, "Estimation of the Electric Field in Atom Probe Tomography
Experiments Using Charge State Ratios", Microsc. Microanal. 30 (2024) 466-475,
doi:10.1093/mam/ozae047. The charge state ratio of an element,

    CSR = C(n+1) / C(n)                                            (their equation 13),

the counts of its ions in the higher over the lower of two charge states, is converted to a field
with their approximation of Kingham's post-ionization curves,

    F = a * (1 - b / (CSR**0.3 + b + 0.256))   V/nm               (equation 14),

a and b per element and pair of charge states (`lime_apt.io.field_coefficients`, their
supplementary file unchanged). The approximation holds for 1e-4 <= CSR <= 1e4 (within 1 % of the
Kingham curve there, by their account); outside that range, and for a CSR of 0 or infinity, the
field is NaN, never a number: equation 14 itself would still give one (16.1 V/nm for Al at CSR 0),
but it means nothing there.

What a field from this method is, and is not:

- It rests on Kingham's post-ionization model, which Kingham estimated to agree with experiment
  within about +-15 %. The model is strictly one for metals; for semiconductors and with laser
  pulsing (where the field is lower and the temperature at the apex higher) it is questionable.
- Different elements give different fields in the same volume (each has its own coefficients, and
  the model is not exact for any); a field "of the specimen" from one element is that element's
  estimate.
- Only atomic ions are covered. Molecular ions have no coefficients and are not used.
- Absolute values are model values. Differences -- between regions, along the measurement, between
  datasets measured alike with the same element -- are the more reliable statement.
"""

from __future__ import annotations

import itertools
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.special import gammaincinv

from lime_apt.analysis.charge_states import (
    ChargeStatePair,
    _isotopologues,
    range_file_ions,
)
from lime_apt.analysis.event_ratio import _groups, histogram_bin_index, ratios_in_blocks
from lime_apt.analysis.multiplicity import projection_edges
from lime_apt.core.events import EVENT_BLOCK, event_blocks, events_in_order
from lime_apt.core.pairs import Cancelled
from lime_apt.core.projection import Projection
from lime_apt.io.field_coefficients import csr_coefficients_for
from lime_apt.io.rrng import RrngData, assign_species

# Range of the charge state ratio over which equation 14 is valid (Tegg et al. 2024).
CSR_MIN = 1e-4
CSR_MAX = 1e4

# Smallest count of both peaks together for a bin of a map to count (`field_map`).
MIN_COUNTS = 100
# Smallest count of the higher charge state for a value; below it the bin gets an upper bound.
MIN_NUMERATOR = 1
# Confidence level of that upper bound (one-sided).
CONFIDENCE = 0.95


def _inside(csr: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.isfinite(csr) & (csr >= CSR_MIN) & (csr <= CSR_MAX)


def field_from_csr(csr, a: float, b: float):
    """Field F (V/nm) from a charge state ratio, equation 14, with the coefficients a and b of the
    element and pair of charge states (`lime_apt.io.field_coefficients.csr_coefficients_for`).

    NaN where the ratio is outside 1e-4 <= CSR <= 1e4, zero, infinite or NaN. `csr` may be a
    number or an array; the result has its shape (a float for a number). See the module
    docstring for what the value means and does not."""
    values = np.asarray(csr, dtype=np.float64)
    inside = _inside(values)
    safe = np.where(inside, values, 1.0)
    field = a * (1.0 - b / (safe**0.3 + b + 0.256))
    field = np.where(inside, field, np.nan)
    return float(field) if field.ndim == 0 else field


def field_error_from_csr(csr, csr_err, a: float, b: float):
    """Error of the field from the error of the charge state ratio, by the derivative of
    equation 14: dF/dCSR = a b 0.3 CSR^-0.7 / (CSR^0.3 + b + 0.256)^2, so
    dF = |dF/dCSR| dCSR (first order). NaN where the field is (`field_from_csr`)."""
    values = np.asarray(csr, dtype=np.float64)
    errors = np.asarray(csr_err, dtype=np.float64)
    inside = _inside(values)
    safe = np.where(inside, values, 1.0)
    derivative = a * b * 0.3 * safe**-0.7 / (safe**0.3 + b + 0.256) ** 2
    result = np.where(inside, np.abs(derivative) * errors, np.nan)
    return float(result) if result.ndim == 0 else result


@dataclass(frozen=True)
class SidebandBackground:
    """A local background under each range of a pair, from two sidebands next to it.

    For a range [lo, hi] the sidebands are [lo - gap - width, lo - gap) and
    (hi + gap, hi + gap + width] (Da), open towards the range, so an ion on the range's bound is
    never also in its sideband; `width` None means the width of the range itself.
    `per_range` gives (width, gap) for single ranges by their index, e.g. a larger gap next to a
    strong peak whose own tail reaches past its range. The background in the range is the mean
    count density of both sidebands times the range's width, i.e. a straight line under the range
    when both sidebands are equally wide and equally far: every ion in a sideband of a range
    counts -(hi - lo) / (2 width) for that range's charge state.

    The estimate is only as good as its sidebands: they must hold background and nothing else.
    `sideband_conflicts` finds sidebands that overlap a range of the range file or may hold
    another ion of it or a doubly charged dimer; the tail of the range's own peak it cannot see
    -- that takes the mass spectrum (and a gap)."""

    width: float | None = None
    gap: float = 0.0
    per_range: Mapping[int, tuple[float | None, float]] = field(default_factory=dict)

    def sidebands(self, ranges: RrngData, index: int) -> tuple[tuple[float, float], tuple[float, float], float]:
        """(left, right, weight) of range `index`: the two sideband windows and the weight with
        which an ion in them counts (negative) for the range."""
        lower = float(ranges.range_lower[index])
        upper = float(ranges.range_upper[index])
        width, gap = self.per_range.get(index, (self.width, self.gap))
        width = upper - lower if width is None else float(width)
        if width <= 0 or gap < 0:
            raise ValueError("sideband width must be > 0 and gap >= 0")
        left = (lower - gap - width, lower - gap)
        right = (upper + gap, upper + gap + width)
        return left, right, (upper - lower) / (2 * width)


@dataclass(frozen=True)
class SidebandConflict:
    """Something other than background that may lie in a sideband: `kind` "range" (the sideband
    overlaps range `what` of the range file, given as "species lo-hi") or "ion" (the m/n of an ion
    of the range file or of a doubly charged dimer of its elements, `what` its name, with the
    natural `abundance` of that isotopic composition within its species)."""

    range_index: int
    side: str
    window: tuple[float, float]
    kind: str
    what: str
    mass_to_charge: float
    abundance: float


def sideband_conflicts(
    ranges: RrngData,
    pair: ChargeStatePair,
    background: SidebandBackground,
    min_abundance: float = 1e-3,
) -> list[SidebandConflict]:
    """Every sideband of `pair`'s ranges that overlaps a range of `ranges`, or in which an ion of
    the range file (a species at a charge one of its ranges holds, every isotopic composition) or
    a doubly charged dimer of its elements may lie, with a natural abundance of at least
    `min_abundance` within its species. An empty list does not make the sidebands clean: the tail
    of a peak, the own one included, is not found this way."""
    elements = sorted({e for composition in ranges.species_composition for e, _ in composition})
    candidates = []
    for composition, n in sorted(range_file_ions(ranges)):
        candidates += [(iso, n) for iso in _isotopologues(composition)]
    for first, second in itertools.combinations_with_replacement(elements, 2):
        composition = ((first, 2),) if first == second else ((first, 1), (second, 1))
        candidates += [(iso, 2) for iso in _isotopologues(composition)]
    conflicts = []
    for index in pair.high_ranges + pair.low_ranges:
        left, right, _ = background.sidebands(ranges, index)
        for side, (lo, hi) in (("left", left), ("right", right)):
            for other, (r_lo, r_hi, species) in enumerate(
                zip(ranges.range_lower, ranges.range_upper, ranges.range_species, strict=True)
            ):
                if r_lo < hi and r_hi > lo:
                    what = f"{ranges.species_names[species]} {r_lo:.3f}-{r_hi:.3f}"
                    conflicts.append(SidebandConflict(index, side, (lo, hi), "range", what, (r_lo + r_hi) / 2, 1.0))
            seen = set()
            for iso, n in candidates:
                name = iso.label + ("+" if n == 1 else f" {n}+")
                if iso.abundance >= min_abundance and lo <= iso.mass / n <= hi and name not in seen:
                    seen.add(name)
                    conflicts.append(SidebandConflict(index, side, (lo, hi), "ion", name, iso.mass / n, iso.abundance))
    return conflicts


@dataclass
class ChargeStateRatio:
    """Charge state ratio and field of one element and pair of charge states, per bin.

    All arrays have one entry per bin. `high` and `low` are the counts C(n+1) and C(n) in the
    pair's ranges; `n_events` the events with an ion in either (or, with a background, in a
    sideband). With a `SidebandBackground`, `high_background` and `low_background` are the
    background estimated under the ranges and every ratio is that of the net counts
    (C - background); without one they are 0.

    Which bins get a value: a bin counts when both peaks together reach `min_counts` and the lower
    charge state has at least one ion. Of these, a bin is `valid` (has a value) when the higher
    charge state, the numerator, reaches `min_numerator`; otherwise it is a `bound`: CSR, F and
    their errors are NaN, and `csr_upper`, `log10_csr_upper` and `field_upper` give the
    one-sided upper limit at `confidence` (NaN everywhere else). Everything derived is NaN in a bin
    that does not count.

    Why the threshold is on the sum: a threshold on the smaller peak -- the numerator, for a
    rare higher charge state -- passes a bin with few counts only when its numerator happens to
    be high, so the values of weak bins come out too high and a map shows a trend with the count
    rate that is not there. The sum does not depend on how the ions split between the two peaks.
    For the same reason `min_numerator` is 1 by default (only a numerator of 0 makes a bound):
    every higher threshold on the numerator brings that selection back.

    The bound: the exact (Garwood) one-sided Poisson upper limit of the numerator count k at
    `confidence`, mu with P(N <= k | mu) = 1 - confidence, divided by the denominator count
    (whose own error is ignored there, it is the larger count). For k = 0 and 0.95 that is
    3.0 counts. 0.95 by default because an upper bound is read as "the value lies below": at the
    1-sigma level of the error bars (0.84) one bin in six of a map would lie above its bound.
    The field bound is F of the CSR bound (F grows with the CSR), NaN where that lies outside
    1e-4 ... 1e4.

    Two errors next to each other: `*_err` over events (`lime_apt.analysis.event_ratio`: the ions
    of one event are not independent), `*_err_poisson` from counting statistics alone,
    dCSR/CSR = sqrt(1/C(n+1) + 1/C(n)) (Tegg et al., equation 19). With a background both include
    the error of its estimate: the sideband ions enter the event sums with their (negative)
    weight, and the Poisson error becomes dCSR/CSR = sqrt(V(n+1)/N(n+1)^2 + V(n)/N(n)^2) with the
    net counts N and V = C + sum of the squared sideband weights.

    With a background a bin counts and gets a value by its gross counts as above, and needs net
    counts > 0 in both charge states for a value; a bin whose net numerator is <= 0 is a bound.
    The bound then uses the gross numerator, which over-estimates it (conservative). The error of log10(CSR) is
    dCSR / (CSR ln 10), that of the field follows from the derivative of equation 14
    (`field_error_from_csr`). The field is NaN where the element and pair have no coefficients
    (`a`, `b` None) or the ratio lies outside 1e-4 ... 1e4."""

    element: str
    n_low: int
    isotopes: tuple[int, ...]
    a: float | None
    b: float | None
    min_counts: float
    min_numerator: float
    confidence: float
    high: np.ndarray
    low: np.ndarray
    n_events: np.ndarray
    valid: np.ndarray
    bound: np.ndarray
    high_background: np.ndarray
    low_background: np.ndarray
    csr_upper: np.ndarray
    log10_csr_upper: np.ndarray
    field_upper: np.ndarray
    csr: np.ndarray
    csr_err: np.ndarray
    csr_err_poisson: np.ndarray
    log10_csr: np.ndarray
    log10_csr_err: np.ndarray
    log10_csr_err_poisson: np.ndarray
    field: np.ndarray
    field_err: np.ndarray
    field_err_poisson: np.ndarray


def _range_index(m_n: np.ndarray, ranges: RrngData) -> np.ndarray:
    """Index of the range every ion falls in, -1 for none and -2 where ranges overlap: species
    assignment (`assign_species`, with its boundary rules) with every range a species of its own."""
    per_range = replace(ranges, range_species=np.arange(ranges.range_lower.size, dtype=np.int64))
    # one thread: called per block, on the blocks' own threads (issue #91)
    return assign_species(m_n, per_range, on_overlap="mark", n_threads=1)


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
    `threading.Event`; when it is set, no further block starts and `Cancelled` is raised. The
    blocks run on threads (`charge_state_ratios`, issue #91), so `bins` may be called from several
    threads at once; the result is bit for bit that of one block after the other.

    Different elements give different fields from the same volume, and absolute values are model
    values (module docstring)."""
    return charge_state_ratios(
        m_n, event, ranges, pair, [(bins, n_bins, min_counts)], cancel,
        min_numerator=min_numerator, confidence=confidence, background=background,
    )[0]  # fmt: skip


# Memory of one thread computing one block of `charge_state_ratios` (issue #91), per ion of the
# block: the block's masses, range indices and the two (or, with a background, four) float64
# weights, held for all its binnings, plus the transients of the largest step -- the bin index of
# a map or `_groups`, about 50 bytes per ion (measured on a dataset of 122 million ions with `tracemalloc`).
FIELD_BYTES_PER_ION = 128
# On top of it, per binning: its bin index while its groups are made.
FIELD_BYTES_PER_ION_AND_BINNING = 8


def charge_state_ratios(
    m_n: np.ndarray,
    event: np.ndarray,
    ranges: RrngData,
    pair: ChargeStatePair,
    binnings: list[tuple[Callable[[int, int], np.ndarray] | None, int, float]],
    cancel: threading.Event | None = None,
    *,
    min_numerator: float = MIN_NUMERATOR,
    confidence: float = CONFIDENCE,
    background: SidebandBackground | None = None,
    n_threads: int | None = None,
    keep_groups: bool | None = None,
) -> list[ChargeStateRatio]:
    """`charge_state_ratio` for several binnings of the same ions at once (issue #91): one
    `ChargeStateRatio` per `(bins, n_bins, min_counts)` of `binnings`, each bit for bit what
    `charge_state_ratio` gives for it alone.

    Every block of whole events (`event_blocks`) is read and assigned to the pair's ranges once;
    then each binning puts it in its bins and makes its (bin, event) groups. The blocks run on a
    thread pool (`n_threads`, None: from the free memory, `FIELD_BYTES_PER_ION` per ion of a
    block and thread) and are combined in block order (`event_ratio.ratios_in_blocks`, which also
    keeps the groups for the second pass of the errors as far as memory allows, `keep_groups`).
    `bins` must be safe to call from several threads at once (the functions of this module
    are). `cancel` is checked before every block."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie between 0 and 1")
    event = np.asarray(event)
    if not events_in_order(event):
        raise ValueError("event must be in order (ions grouped by event, events ascending)")
    blocks = list(event_blocks(event, EVENT_BLOCK))
    high_ranges = np.asarray(pair.high_ranges, dtype=np.int64)
    low_ranges = np.asarray(pair.low_ranges, dtype=np.int64)
    sides = None
    if background is not None:
        sides = {
            "high": [background.sidebands(ranges, i) for i in pair.high_ranges],
            "low": [background.sidebands(ranges, i) for i in pair.low_ranges],
        }

    def sideband_weight(values, which):
        weight = np.zeros(values.size)
        for left, right, w in sides[which]:
            inside = ((values >= left[0]) & (values < left[1])) | ((values > right[0]) & (values <= right[1]))
            weight[inside] += w
        return weight

    def block_groups(start, stop, first):
        values = np.asarray(m_n[start:stop])
        index = _range_index(values, ranges)
        high = np.isin(index, high_ranges).astype(np.float64)
        low = np.isin(index, low_ranges).astype(np.float64)
        block_event = np.asarray(event[start:stop])
        if sides is None:
            numerator, denominator = high, low
        else:
            high_bg = sideband_weight(values, "high")
            low_bg = sideband_weight(values, "low")
            numerator, denominator = high - high_bg, low - low_bg
        groups, extras = [], []
        for bins, n_bins, _ in binnings:
            if bins is not None:
                bin_index = np.asarray(bins(start, stop))
            else:
                bin_index = None if sides is None else np.zeros(stop - start, dtype=np.int64)
            groups.append(_groups(block_event, numerator, denominator, bin_index, n_bins))
            if sides is not None and first:
                # gross counts, background and its variance per bin, summed in block order below
                ok = (bin_index >= 0) & (bin_index < n_bins)
                b = bin_index[ok]
                extra = {
                    name: np.bincount(b, weights=v[ok], minlength=n_bins)
                    for name, v in (("high", high), ("low", low), ("high_bg", high_bg), ("low_bg", low_bg))
                }
                extra["high_var"] = np.bincount(b, weights=high_bg[ok] ** 2, minlength=n_bins)
                extra["low_var"] = np.bincount(b, weights=low_bg[ok] ** 2, minlength=n_bins)
                extras.append(extra)
        return groups, extras

    counted, extras = ratios_in_blocks(
        blocks, block_groups, [n for _, n, _ in binnings],
        bytes_per_ion=FIELD_BYTES_PER_ION + FIELD_BYTES_PER_ION_AND_BINNING * len(binnings),
        n_threads=n_threads, keep_groups=keep_groups, cancel=cancel, purpose="charge state ratio",
    )  # fmt: skip
    results = []
    for k, ((_, n_bins, min_counts), ratio) in enumerate(zip(binnings, counted, strict=True)):
        if sides is None:
            results.append(_derived(pair, ratio, min_counts, min_numerator, confidence))
            continue
        sums = {name: np.zeros(n_bins) for name in ("high", "low", "high_bg", "low_bg", "high_var", "low_var")}
        for block_extras in extras:  # in block order, as the one-thread loop added them
            for name in sums:
                sums[name] += block_extras[k][name]
        results.append(_derived(
            pair, ratio, min_counts, min_numerator, confidence,
            gross=(sums["high"], sums["low"]),
            background=(sums["high_bg"], sums["low_bg"]),
            variance=(sums["high"] + sums["high_var"], sums["low"] + sums["low_var"]),
        ))  # fmt: skip
    return results


# Per ion of a block and thread, for each pair beyond the first in `charge_state_ratios_for_pairs`:
# its two weights (16 bytes) while its groups are made; the groups themselves hold only that
# pair's ions, a small share of all.
FIELD_BYTES_PER_ION_AND_PAIR = 16


def charge_state_ratios_for_pairs(
    m_n: np.ndarray,
    event: np.ndarray,
    ranges: RrngData,
    pairs: list[ChargeStatePair],
    binnings: list[tuple[Callable[[int, int], np.ndarray] | None, int, float]],
    cancel: threading.Event | None = None,
    *,
    min_numerator: float = MIN_NUMERATOR,
    confidence: float = CONFIDENCE,
    n_threads: int | None = None,
    keep_groups: bool | None = None,
) -> list[list[ChargeStateRatio]]:
    """`charge_state_ratios` of several pairs of the same range file at once (issue #125):
    `result[i][k]` is the `ChargeStateRatio` of `pairs[i]` in `binnings[k]`, each bit for bit what
    `charge_state_ratios` gives for that pair alone (no background).

    Every block of whole events is read and assigned to the ranges once, and the bins of each
    binning are computed once; then each pair counts its own ions into them. The (pair, binning)
    ratios go through `ratios_in_blocks` like the binnings of one pair: combined in block order on
    the thread pool, so each is the same as computed alone. `cancel` is checked before every block."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie between 0 and 1")
    event = np.asarray(event)
    if not events_in_order(event):
        raise ValueError("event must be in order (ions grouped by event, events ascending)")
    blocks = list(event_blocks(event, EVENT_BLOCK))
    sides = [(np.asarray(p.high_ranges, dtype=np.int64), np.asarray(p.low_ranges, dtype=np.int64)) for p in pairs]

    def block_groups(start, stop, _first):
        values = np.asarray(m_n[start:stop])
        index = _range_index(values, ranges)
        block_event = np.asarray(event[start:stop])
        bin_indices = [None if bins is None else np.asarray(bins(start, stop)) for bins, _, _ in binnings]
        groups = []
        for high_ranges, low_ranges in sides:
            high = np.isin(index, high_ranges).astype(np.float64)
            low = np.isin(index, low_ranges).astype(np.float64)
            for (_, n_bins, _), bin_index in zip(binnings, bin_indices, strict=True):
                groups.append(_groups(block_event, high, low, bin_index, n_bins))
        return groups, None

    n_ratios = [n for _ in pairs for _, n, _ in binnings]
    bytes_per_ion = (FIELD_BYTES_PER_ION + FIELD_BYTES_PER_ION_AND_BINNING * len(n_ratios)
                     + FIELD_BYTES_PER_ION_AND_PAIR * max(len(pairs) - 1, 0))  # fmt: skip
    counted, _ = ratios_in_blocks(
        blocks, block_groups, n_ratios, bytes_per_ion=bytes_per_ion,
        n_threads=n_threads, keep_groups=keep_groups, cancel=cancel, purpose="charge state ratios of every pair",
    )  # fmt: skip
    results, k = [], 0
    for pair in pairs:
        row = []
        for _, _, min_counts in binnings:
            row.append(_derived(pair, counted[k], min_counts, min_numerator, confidence))
            k += 1
        results.append(row)
    return results


def compute_field_maps_for_pairs(
    m_n: np.ndarray,
    event: np.ndarray,
    ranges: RrngData,
    pairs: list[ChargeStatePair],
    planned: list[PlannedMap],
    cancel: threading.Event | None = None,
    *,
    n_threads: int | None = None,
    keep_groups: bool | None = None,
) -> list[list[ChargeStateRatio]]:
    """The results of the planned maps (`field_map_plan`, `field_projection_map_plan`) for every
    pair of `pairs`, in one pass over the ions (`charge_state_ratios_for_pairs`): `result[i][k]` of
    `pairs[i]` on `planned[k]`, each the same, bit for bit, as `compute_field_maps` of that pair. The
    planned layouts are shared by the pairs and keep `result` None."""
    binnings = [(p.bins, int(np.prod(p.layout.shape)), p.min_counts) for p in planned]
    return charge_state_ratios_for_pairs(m_n, event, ranges, pairs, binnings, cancel, n_threads=n_threads, keep_groups=keep_groups)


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


@dataclass
class FieldMap:
    """`ChargeStateRatio` over bins of detector x, detector y and ion sequence.

    `result`'s arrays are flat over `shape` = (len(x_edges)-1, len(y_edges)-1, sequence_bins),
    C order; `grid(values)` reshapes one of them. Detector edges are in mm (the units of
    `det_x`/`det_y`). The ion sequence is cut by event into `sequence_bins` parts of equal numbers
    of events, so an event never falls into two sequence bins (it may fall into two detector bins,
    each with only its ions there)."""

    x_edges: np.ndarray
    y_edges: np.ndarray
    sequence_bins: int
    first_event: int
    n_events_total: int
    result: ChargeStateRatio | None = None

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.x_edges.size - 1, self.y_edges.size - 1, self.sequence_bins)

    def grid(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values).reshape(self.shape)

    def ion_bin(self, det_x: np.ndarray, det_y: np.ndarray, event: np.ndarray) -> np.ndarray:
        """Flat bin index of every ion given (int64), -1 outside the detector edges."""
        ix = histogram_bin_index(np.asarray(det_x, dtype=np.float64), self.x_edges)
        iy = histogram_bin_index(np.asarray(det_y, dtype=np.float64), self.y_edges)
        sequence = (np.asarray(event, dtype=np.int64) - self.first_event) * self.sequence_bins // self.n_events_total
        _, ny, ns = self.shape
        flat = (ix * ny + iy) * ns + sequence
        flat[(ix < 0) | (iy < 0) | (sequence < 0) | (sequence >= ns)] = -1
        return flat


def _detector_edges(values: np.ndarray, bin_size: float) -> np.ndarray:
    """Edges `bin_size` apart, on multiples of it, covering every finite value (in blocks)."""
    low = high = None
    for start in range(0, values.size, EVENT_BLOCK):
        block = np.asarray(values[start : start + EVENT_BLOCK], dtype=np.float64)
        block = block[np.isfinite(block)]
        if block.size:
            low = block.min() if low is None else min(low, block.min())
            high = block.max() if high is None else max(high, block.max())
    if low is None:
        raise ValueError("no finite detector coordinate")
    first = np.floor(low / bin_size) * bin_size
    count = max(int(np.ceil((high - first) / bin_size)), 1)
    edges = first + bin_size * np.arange(count + 1)
    if edges[-1] < high:
        edges = np.append(edges, edges[-1] + bin_size)
    return edges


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
    planned = field_map_plan(event, det_x, det_y, detector_bin_size, sequence_bins, min_counts)
    compute_field_maps(
        m_n, event, ranges, pair, [planned], cancel,
        min_numerator=min_numerator, confidence=confidence, background=background,
    )  # fmt: skip
    return planned.layout


@dataclass
class PlannedMap:
    """A map of `field_map` or `field_projection_map` before it is computed: its `layout` (a
    `FieldMap` or `ProjectionFieldMap`, `result` None), the bin function of its ions (`bins(start,
    stop)`, -1 for an ion in no bin) and its `min_counts`. `compute_field_maps` fills in the
    results of several at once (issue #91)."""

    layout: FieldMap | ProjectionFieldMap
    bins: Callable[[int, int], np.ndarray]
    min_counts: float


def field_map_plan(
    event: np.ndarray,
    det_x: np.ndarray,
    det_y: np.ndarray,
    detector_bin_size: float,
    sequence_bins: int = 1,
    min_counts: float = MIN_COUNTS,
) -> PlannedMap:
    """The bins of `field_map`, not yet computed: its edges (from every finite detector
    coordinate, a `ValueError` if there is none) and the bin function."""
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

    return PlannedMap(layout, bins, min_counts)


def compute_field_maps(
    m_n: np.ndarray,
    event: np.ndarray,
    ranges: RrngData,
    pair: ChargeStatePair,
    planned: list[PlannedMap],
    cancel: threading.Event | None = None,
    *,
    min_numerator: float = MIN_NUMERATOR,
    confidence: float = CONFIDENCE,
    background: SidebandBackground | None = None,
    n_threads: int | None = None,
    keep_groups: bool | None = None,
) -> None:
    """Sets the `result` of every planned map (`field_map_plan`, `field_projection_map_plan`) of
    `pair`, in one pass over the ions, on threads (`charge_state_ratios`, issue #91): each the
    same, bit for bit, as computing it alone."""
    binnings = [(p.bins, int(np.prod(p.layout.shape)), p.min_counts) for p in planned]
    results = charge_state_ratios(
        m_n, event, ranges, pair, binnings, cancel,
        min_numerator=min_numerator, confidence=confidence, background=background,
        n_threads=n_threads, keep_groups=keep_groups,
    )  # fmt: skip
    for p, result in zip(planned, results, strict=True):
        p.layout.result = result


@dataclass
class ProjectionFieldMap:
    """`ChargeStateRatio` on the pixels of a projection of the reconstruction (issue #72): the
    top view or a side view at an angle (`lime_apt.core.projection.Projection`), every ion of the
    whole measurement summed along the direction of view. `result`'s arrays are flat over `shape` =
    (len(h_edges)-1, len(v_edges)-1), C order; `grid(values)` reshapes one of them. Edges in nm,
    those of the PME map of the same pixel size (`lime_apt.analysis.multiplicity.
    projection_edges`)."""

    projection: Projection
    h_edges: np.ndarray
    v_edges: np.ndarray
    result: ChargeStateRatio | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return (self.h_edges.size - 1, self.v_edges.size - 1)

    def grid(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values).reshape(self.shape)

    def ion_bin(self, h: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Flat pixel index of every ion at the map coordinates (h, v) (int64), -1 outside."""
        ih = histogram_bin_index(np.asarray(h), self.h_edges)
        iv = histogram_bin_index(np.asarray(v), self.v_edges)
        flat = ih * self.shape[1] + iv
        flat[(ih < 0) | (iv < 0)] = -1
        return flat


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
    planned = field_projection_map_plan(event, x, y, z, projection, pixel_size, min_counts, cancel, keep=keep, edges=edges)
    compute_field_maps(
        m_n, event, ranges, pair, [planned], cancel,
        min_numerator=min_numerator, confidence=confidence, background=background,
    )  # fmt: skip
    return planned.layout


def field_projection_map_plan(
    event: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    projection: Projection,
    pixel_size: float,
    min_counts: float = MIN_COUNTS,
    cancel: threading.Event | None = None,
    *,
    keep: Callable[[int, int], np.ndarray] | None = None,
    edges: tuple[np.ndarray, np.ndarray] | None = None,
) -> PlannedMap:
    """The pixels of `field_projection_map`, not yet computed: the grid (`edges`, or that of every
    ion) and the bin function, with the ions `keep` leaves out in no pixel."""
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

    return PlannedMap(layout, bins, min_counts)


@dataclass
class PerIonField:
    """The value of every ion's bin (float32): log10(CSR) and the field, each with its error over
    events. NaN outside the map and in a bin without a value, including a bin with only an upper
    bound (`ChargeStateRatio.bound`)."""

    log10_csr: np.ndarray
    log10_csr_err: np.ndarray
    field: np.ndarray
    field_err: np.ndarray


def field_per_ion(
    result: FieldMap,
    det_x: np.ndarray,
    det_y: np.ndarray,
    event: np.ndarray,
    cancel: threading.Event | None = None,
) -> PerIonField:
    """Every ion gets the values of its bin of `result` (`field_map`), in blocks; cancelable."""
    event = np.asarray(event)
    n = event.size
    out = PerIonField(*(np.full(n, np.nan, dtype=np.float32) for _ in range(4)))
    sources = (
        (out.log10_csr, result.result.log10_csr),
        (out.log10_csr_err, result.result.log10_csr_err),
        (out.field, result.result.field),
        (out.field_err, result.result.field_err),
    )
    for start in range(0, n, EVENT_BLOCK):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        stop = min(start + EVENT_BLOCK, n)
        index = result.ion_bin(det_x[start:stop], det_y[start:stop], event[start:stop])
        inside = index >= 0
        for target, values in sources:
            target[start:stop][inside] = values[index[inside]]
    return out
