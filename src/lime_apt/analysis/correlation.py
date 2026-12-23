"""Saxey correlation histogram.

Corresponds to EPOSA's `plot 'CorrelationHistogram'` (legacy MATLAB
application): fixed 0.1 Da bin width,
configurable mass range, symmetrized (each pair entered as both (m1, m2)
and (m2, m1)). Per CONTRIBUTING.md ("Code conventions"), built with `fast_histogram`
rather than `np.histogram2d`. When `fast_histogram` cannot be imported (Smart App Control blocks
its compiled module now and then, issue #97), `lime_apt.core.uniform_histogram.histogram2d` takes
its place, with the same arithmetic and bit-identical counts, only slower; a warning says so once.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from lime_apt.core.pairs import (
    CONTROL_BLOCK,
    CONTROL_MIXES,
    EventMixingControl,
    pair_thread_count,
)
from lime_apt.core.threads import ordered_map
from lime_apt.io.epos import EposData

log = logging.getLogger(__name__)

try:
    from fast_histogram import histogram2d
except ImportError as _exc:  # e.g. blocked by Smart App Control (issue #97)
    from lime_apt.core.uniform_histogram import histogram2d

    log.warning(
        "fast_histogram could not be imported (%s); the 2D histograms use the NumPy version "
        "instead: the same counts, slower",
        _exc,
    )


@dataclass
class SaxeyHistogram:
    """Symmetrized 2D mass-pair correlation histogram.

    `counts[a, b]` is the number of (m1, m2) entries falling in bin `a` of
    `edges` for m1 and bin `b` of `edges` for m2; both axes share the same
    `edges`, since m1 and m2 are the same physical quantity. Because every
    pair contributes both (m_n[i], m_n[j]) and (m_n[j], m_n[i]), `counts`
    is symmetric: `counts[a, b] == counts[b, a]`.
    """

    counts: np.ndarray
    edges: np.ndarray


def _saxey_axes(bin_width: float, mass_range: tuple[float, float]) -> tuple[float, float, int, np.ndarray]:
    lo, hi = mass_range
    n_bins = round((hi - lo) / bin_width)
    return lo, hi, n_bins, np.linspace(lo, hi, n_bins + 1)


def _saxey_counter(m_n: np.ndarray, lo: float, hi: float, n_bins: int):
    """`count(i, j)`: the histogram of the pairs `(i, j)` as entries `(m_n[i], m_n[j])`.

    Only one orientation is entered; `_symmetrize` adds the other. The mass arrays of a block
    are all that is ever held per pair (`fast_histogram` converts them in small buffers, the NumPy
    fallback in chunks of `uniform_histogram.CHUNK`).
    """

    def count(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return histogram2d(m_n[i], m_n[j], bins=n_bins, range=[[lo, hi], [lo, hi]])

    return count


def _saxey_thread_count(n_pairs: int, block_size: int, n_bins: int, fixed_histograms: int, purpose: str) -> int:
    """Threads for a Saxey histogram: every block's result is a float64 histogram of its own."""
    histogram_bytes = 8 * n_bins * n_bins
    return pair_thread_count(n_pairs, block_size, histogram_bytes, fixed_histograms * histogram_bytes, purpose)


def _symmetrize(acc: np.ndarray) -> np.ndarray:
    """`acc` plus its transpose: entering each pair as (m1, m2) and as (m2, m1) is the
    histogram of the first orientation plus that histogram transposed, exactly."""
    return acc + acc.T


def saxey_histogram(
    m_n: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    bin_width: float = 0.1,
    mass_range: tuple[float, float] = (0.0, 500.0),
    dtype: np.dtype = np.float32,
    cancel: threading.Event | None = None,
    *,
    block_size: int | None = None,
    n_threads: int | None = None,
) -> SaxeyHistogram:
    """Symmetrized 2D mass-to-charge correlation histogram for the pairs `(i, j)`.

    `m_n` is the per-ion mass-to-charge array; `i`/`j` are pair index
    arrays (e.g. from `lime_apt.core.pairs.event_pairs`). Each pair
    contributes two entries, `(m_n[i], m_n[j])` and `(m_n[j], m_n[i])`, so
    the result is symmetric about its diagonal — this is the standard
    presentation of a Saxey plot and lets dissociation partners show up on
    both sides of the diagonal regardless of pair index order.

    `bin_width` (default 0.1 Da) and `mass_range` (default 0-500 Da) apply
    to both axes. 500 Da rather than 200 Da: molecular ions of heavier
    materials (multi-atom complexes of heavy elements, e.g. Sb/Te
    clusters) commonly land well above
    200 Da, and a range that clips them silently drops real data rather
    than just enlarging an empty margin — narrow it back down with
    `mass_range=(0, 200)` for lighter-material datasets where 500 Da would
    only waste bins.

    `dtype` (default `float32`) is the returned `counts` array's dtype. A
    500 Da default range at 0.1 Da bins is already a 5000x5000 histogram;
    at `float64` that alone is 200 MB, so `float32` (100 MB) is the
    default. Counts this large don't need `float64` precision anyway.

    The pairs are counted in blocks of `block_size` (None: `CONTROL_BLOCK`) on `n_threads`
    threads (None: from the free memory, `lime_apt.core.pairs.pair_thread_count`) and added in
    block order (issue #68); the result does not depend on either.

    `cancel` is a `threading.Event`; when it is set, the next block of pairs raises `Cancelled`
    (`lime_apt.core.pairs`) instead of being counted. It changes nothing else.
    """
    m_n = np.asarray(m_n)
    i = np.asarray(i)
    j = np.asarray(j)

    lo, hi, n_bins, edges = _saxey_axes(bin_width, mass_range)
    block_size = CONTROL_BLOCK if block_size is None else max(int(block_size), 1)
    if n_threads is None:
        n_threads = _saxey_thread_count(i.size, block_size, n_bins, 2, "Saxey histogram")
    count = _saxey_counter(m_n, lo, hi, n_bins)
    acc = np.zeros((n_bins, n_bins))
    blocks = (slice(start, start + block_size) for start in range(0, i.size, block_size))
    for counted in ordered_map(lambda block: count(i[block], j[block]), blocks, n_threads, cancel):
        acc += counted
    counts = _symmetrize(acc).astype(dtype)

    return SaxeyHistogram(counts=counts, edges=edges)


@dataclass
class SaxeyCorrelationSignificance:
    """Mass-pair correlation significance over an event-mixing control.

    `real_hist`/`control_hist` are the raw (unnormalized) counts from `saxey_histogram`, for
    the real pairs used and for the control (all mixes summed), on the same `edges`.
    `excess` is `real_hist` minus the expectation `E = scale * control_hist`, with `scale` the
    ratio of real to control pairs. `significance` is that excess in standard deviations under
    the null hypothesis (no correlation): the real count is then Poisson with mean `E`, the
    control adds its own counting noise `scale**2 * control_hist`, so
    `significance = excess / sqrt(E * (1 + scale))`. The variance deliberately uses `E`, not
    the observed real count: with the observed count, a bin far below its expectation (a
    self-mass node, see below) got a variance dominated by the control alone, and its
    significance grew with the number of mixes (by about sqrt(10) from one to ten mixes on
    an alloy dataset). Under the null hypothesis the value no longer depends on the number of mixes
    beyond the control-noise factor `1 + scale` (2 for one mix, 1.1 for ten).
    In the variance term only, `control_hist` is floored at 1, so a bin with real counts but
    no control counts gets a finite (large) significance instead of a division by zero. Bins
    where both histograms are zero are NaN; there is no minimum-count threshold otherwise.
    `n_events_without_partner`/`n_pairs_excluded`: multiple events without a partner of
    their multiplicity within the window, excluded from both histograms, and their pairs.

    `significance` is the field to read this result from -- a plain quotient of the two
    histograms is not offered, because it is dominated by low-statistics bins (a handful of
    real counts against zero control counts already produces an enormous but meaningless
    ratio). `significance` folds the actual counting statistics of both histograms into one
    number and stays comparable across bins with very different count levels.

    A negative `significance` at the self-mass node of a common species (m1 ~ m2 ~ that
    species' mass) is not necessarily a real anti-correlation. Two ions of near-identical
    mass also arrive at near-identical time-of-flight, and detector dead time preferentially
    loses one ion of a close-in-time pair. Real pairs share that near-simultaneous arrival;
    the control pairs, always from different pulses, do not -- which depresses the observed
    real count below the control's prediction right at that node. Check for this dead-time
    explanation before reading a negative-significance node as evidence against pairing.
    """

    edges: np.ndarray
    real_hist: np.ndarray
    control_hist: np.ndarray
    excess: np.ndarray
    significance: np.ndarray
    n_events_without_partner: int
    n_pairs_excluded: int


def saxey_correlation_significance(
    m_n: np.ndarray,
    event: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    bin_width: float = 1.0,
    mass_range: tuple[float, float] = (0.0, 500.0),
    window: int = 100,
    mixes: int = CONTROL_MIXES,
    seed: int = 0,
    cancel: threading.Event | None = None,
    *,
    block_size: int | None = None,
    n_threads: int | None = None,
) -> SaxeyCorrelationSignificance:
    """Significance of the real pairs' Saxey histogram over an event-mixing control.

    `m_n`/`event` are the full per-ion arrays; `i`/`j` are the real pair index arrays (e.g.
    from `lime_apt.core.pairs.event_pairs`).

    The control is the same event mixing as for the detector pair correlation
    (`lime_apt.core.pairs.event_mixing_control_pairs`): for each real pair, a randomly chosen
    ion of its event and a randomly chosen ion of another event of the same multiplicity at
    most `window` multiple events away, repeated `mixes` times with fresh partners and ions.
    Matching the multiplicity gives the control the same ion population as the real pairs --
    the mass spectrum differs between doubles and larger events -- and the window keeps slow
    drift in mass calibration over a long acquisition out of it. Random positions within
    the events matter: ions of an event are sorted by time of flight, and fixed positions
    would copy that ordering into the control (see `event_mixing_control_pairs`). Events
    without a partner are left out of both histograms. `seed` makes the draw reproducible.

    See `SaxeyCorrelationSignificance` for what `significance` means, why a quotient isn't
    offered, and the dead-time caveat on negative significance at a common species'
    self-mass node.

    Real and control pairs are counted in blocks of `block_size` pairs (None: the default of
    `EventMixingControl`, `CONTROL_BLOCK`) on `n_threads` threads (None: from the free memory, `lime_apt.core.pairs.pair_thread_count`)
    and added in block order; the random numbers are drawn on the calling thread, in the same
    order as on one (`EventMixingControl.count_mixes`, issue #68). The result does not depend on
    either.

    `cancel` is a `threading.Event`; when it is set, the next block of real or control pairs
    raises `Cancelled` (`lime_apt.core.pairs`) and there is no result. It changes nothing else:
    the result is bit-identical with or without it.
    """
    m_n = np.asarray(m_n)
    event = np.asarray(event)
    i = np.asarray(i)
    j = np.asarray(j)

    lo, hi, n_bins, edges = _saxey_axes(bin_width, mass_range)
    rng = np.random.default_rng(seed)
    blocks = {} if block_size is None else {"block_size": block_size}
    control = EventMixingControl(event, i, j, window, rng, cancel=cancel, **blocks)
    if n_threads is None:
        # fixed: the real, control and one mix's accumulators
        n_threads = _saxey_thread_count(i.size, control.block_size, n_bins, 3, "Saxey significance")
    count = _saxey_counter(m_n, lo, hi, n_bins)

    real_acc = np.zeros((n_bins, n_bins))
    for counted in control.count_real(count, n_threads):
        real_acc += counted
    real_hist = _symmetrize(real_acc).astype(np.float32)
    del real_acc

    def count_with_size(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, int]:
        return count(a, b), a.size

    # One mix at a time, each into its own accumulator that is rounded to float32 like a
    # `saxey_histogram` result before it is added -- as when every mix was a separate call.
    ctrl_counts = np.zeros((n_bins, n_bins))
    n_control = 0
    for mix_counts in control.count_mixes(count_with_size, mixes, n_threads):
        mix_acc = np.zeros((n_bins, n_bins))
        for counted, n in mix_counts:
            mix_acc += counted
            n_control += n
        ctrl_counts += _symmetrize(mix_acc).astype(np.float32)
        mix_acc = counted = None  # not held while the next mix's partners are drawn

    real_counts = real_hist.astype(np.float64)
    n_real = control.n_real
    # No real pairs used (no multiple events, or none with a partner) means no control pairs
    # either; 0.0 keeps everything zero instead of dividing 0 by 0.
    scale = (n_real / n_control) if n_control else 0.0
    expected = scale * ctrl_counts
    excess = real_counts - expected
    # Variance under the null hypothesis: Poisson real count with mean E = scale * C, plus the
    # control's own noise scale**2 * C, i.e. scale * (1 + scale) * C. C is floored at 1 here only,
    # so a bin with real counts but no control counts does not divide by zero.
    variance = scale * (1.0 + scale) * np.maximum(ctrl_counts, 1.0)

    valid = ((real_counts > 0) | (ctrl_counts > 0)) & (variance > 0)
    significance = np.full(excess.shape, np.nan, dtype=np.float64)
    significance[valid] = excess[valid] / np.sqrt(variance[valid])

    return SaxeyCorrelationSignificance(
        edges=edges,
        real_hist=real_hist,
        control_hist=ctrl_counts,
        excess=excess,
        significance=significance,
        n_events_without_partner=control.n_without_partner,
        n_pairs_excluded=int(i.size - n_real),
    )


@dataclass
class CorrelationHistogram:
    """Generic 2D histogram of two arbitrary per-ion quantities.

    `counts[a, b]` is the number of entries with `a` in bin `a` of
    `a_edges` and `b` in bin `b` of `b_edges`. Not symmetrized — unlike
    `SaxeyHistogram`, `a` and `b` are generally different physical
    quantities, so there is no `(b, a)` counterpart to add.
    """

    a_edges: np.ndarray
    b_edges: np.ndarray
    counts: np.ndarray


# Ions per block when `correlation_histogram` looks for the ions at the maximum (bool temporaries
# of this size, nothing that grows with the dataset).
_CLOSE_CHUNK = 1 << 22


@dataclass(frozen=True)
class CorrelationAxis:
    """Bin count and value range of one axis of `correlation_histogram`, from `correlation_axis`.

    `integers_per_bin` is the number of whole numbers each bin spans for an integer quantity,
    `None` for a continuous one.
    """

    n_bins: int
    range: tuple[float, float]
    integers_per_bin: int | None = None


def correlation_axis(values: np.ndarray, n_bins: int, integer: bool = False) -> CorrelationAxis:
    """Bins and range for one axis of `correlation_histogram` (issue #99).

    - Continuous quantity (`integer=False`): `n_bins` bins over exactly `(min, max)`. A single
      distinct value gives the range `(v, v + 1)`. The histogram itself counts `lo <= v < hi`
      (`fast_histogram`), so ions at `max` are only counted with `close_last_bin=True` in
      `correlation_histogram`, which puts them into the last bin like `np.histogram` does.
    - Integer quantity (`integer=True`: multiplicity, pulses since the previous event): the bins
      are centered on whole numbers (edges at k +- 0.5) and each spans the same whole number of
      integers; every value lies inside, so nothing needs closing. `n_bins` is an upper limit:
      with at most `n_bins` distinct values in `min..max` there is one bin per integer
      (width 1); with more, the width is the next whole number >= n_values / n_bins and the
      number of bins is the fewest that cover `min..max`, which is never above `n_bins`. The last
      bin then reaches beyond `max` by the integers that are left to fill it, so all bins stay
      equally wide.

    Whether an axis is an integer one is a property of the quantity the caller states, never
    concluded from the values.
    """
    if n_bins < 1:
        raise ValueError("the number of bins must be at least 1")
    lo_value = np.min(values)
    hi_value = np.max(values)
    if integer:
        lo = int(lo_value)
        n_values = int(hi_value) - lo + 1
        width = -(-n_values // n_bins)
        n_used = -(-n_values // width)
        return CorrelationAxis(n_used, (lo - 0.5, lo - 0.5 + n_used * width), width)
    lo = float(lo_value)
    hi = float(hi_value)
    if hi <= lo:
        return CorrelationAxis(n_bins, (lo, lo + 1.0))
    return CorrelationAxis(n_bins, (lo, hi))


def correlation_histogram(
    a: np.ndarray,
    b: np.ndarray,
    bins_a: int,
    range_a: tuple[float, float],
    bins_b: int,
    range_b: tuple[float, float],
    close_last_bin: bool = False,
) -> CorrelationHistogram:
    """2D histogram of any two per-ion quantities `a` and `b`.

    Corresponds to EPOSA's `plot 'CorrelationAnalysis'` (legacy MATLAB
    application), which lets the user
    pick two of `x, y, z, dx, dy, Multiplicity, Nulls, Radialabstand,
    Voltage, Mass, TOF` from a dropdown. This function takes `a`/`b` as
    plain arrays instead of a string-based selection — see
    `epos_correlation_fields` for a helper that extracts exactly those
    named quantities from an `EposData`.

    Built with `fast_histogram` rather than `np.histogram2d`, per CONTRIBUTING.md ("Code conventions") and matching `saxey_histogram`. `fast_histogram` only
    supports evenly spaced bins over a fixed range, not arbitrary edges, so
    `bins_a`/`range_a` and `bins_b`/`range_b` give the bin count and
    `(lo, hi)` value range for each axis directly, analogous to
    `saxey_histogram`'s `bin_width`/`mass_range`.

    `fast_histogram` counts `lo <= v < hi`, so an ion whose `a` or `b` equals the upper end of
    its range is not counted. With `close_last_bin=True` such an ion is counted in the last bin
    of that axis, as `np.histogram` does (issue #99; for a range `(min, max)` of the data every
    ion is then counted). Its other coordinate is unchanged, so an ion outside the range of the
    other axis stays uncounted. Only the counting sees the replacement (the value is set to the
    middle of the last bin, `lo + (n - 0.5) * width`, on a copy of the ions concerned, block by
    block): `a` and `b` are never modified.
    """
    a = np.asarray(a)
    b = np.asarray(b)

    a_lo, a_hi = range_a
    b_lo, b_hi = range_b
    a_edges = np.linspace(a_lo, a_hi, bins_a + 1)
    b_edges = np.linspace(b_lo, b_hi, bins_b + 1)

    counts = histogram2d(a, b, bins=[bins_a, bins_b], range=[[a_lo, a_hi], [b_lo, b_hi]])
    if close_last_bin:
        # An ion with a == a_hi or b == b_hi is outside the half-open range on that axis, so the
        # call above counted none of them; count exactly these, with that value moved into the
        # last bin.
        mid_a = a_lo + (bins_a - 0.5) * (a_hi - a_lo) / bins_a
        mid_b = b_lo + (bins_b - 0.5) * (b_hi - b_lo) / bins_b
        for start in range(0, a.shape[0], _CLOSE_CHUNK):
            block_a = a[start : start + _CLOSE_CHUNK]
            block_b = b[start : start + _CLOSE_CHUNK]
            at_max = (block_a == a_hi) | (block_b == b_hi)
            if not at_max.any():
                continue
            sub_a = np.array(block_a[at_max], dtype=np.float64)
            sub_b = np.array(block_b[at_max], dtype=np.float64)
            sub_a[sub_a == a_hi] = mid_a
            sub_b[sub_b == b_hi] = mid_b
            counts = counts + histogram2d(
                sub_a, sub_b, bins=[bins_a, bins_b], range=[[a_lo, a_hi], [b_lo, b_hi]]
            )

    return CorrelationHistogram(a_edges=a_edges, b_edges=b_edges, counts=counts)


def _forward_fill_first_ion(values: np.ndarray, ipp: np.ndarray) -> np.ndarray:
    """Broadcast each event's first-ion `values` entry to every ion of that event.

    `ipp` follows the raw .epos convention (CONTRIBUTING.md, "Code conventions"): nonzero only on an event's first ion, giving that
    event's ion count, zero on every subsequent ion. This is the same
    `np.repeat`-by-`ipp` construction `read_epos` uses to build
    `EposData.mult`/`EposData.event` from `EposData.ipp` — applied here to
    an arbitrary first-ion-only quantity instead of `ipp` itself.
    """
    first = ipp > 0
    return np.repeat(values[first], ipp[first])


def epos_correlation_fields(data: EposData) -> Mapping[str, np.ndarray]:
    """Named quantities for `correlation_histogram`, extracted from an `EposData`.

    Provides the same set `plot 'CorrelationAnalysis'` offers in the
    legacy application (see `correlation_histogram`), under descriptive
    names:

    - `"x"`, `"y"`, `"z"` — reconstruction coordinates (nm)
    - `"det_x"`, `"det_y"` — detector coordinates (mm)
    - `"multiplicity"` — `data.mult`
    - `"pslep"` — pulses since the previous event ("Nulls" in the legacy
      app), forward-filled from each event's first ion to every ion of
      that event (`_forward_fill_first_ion`). `data.pslep` itself only
      carries the true value on an event's first ion and is `0` on every
      subsequent ion (the value is simply not recorded there); passing it
      through unfilled would put every multiple event's non-first ions
      at `pslep == 0` regardless of that event's actual pulse gap, which
      inflates whichever bin contains 0 with ions that have nothing in
      common except being a later ion of some multiple event — visible
      as an artificial spike in both this histogram and the PME-vs-pslep
      profile (`correlations_view.py`).
    - `"detector_radius"` — distance to the detector center,
      `hypot(det_x, det_y)` (mm); derived, not a field of `EposData` itself
    - `"voltage"` — `data.v_dc`, the standing high voltage (V)
    - `"mass"` — `data.m_n`, mass-to-charge (Da)
    - `"tof"` — time-of-flight (ns)

    A read-only mapping whose derived entries (`"pslep"`, `"detector_radius"`) are computed when
    they are looked up, each time, not when the mapping is made (issue #51): a histogram of two
    quantities needs two of them, and the forward fill and the radius are 0.25 GiB each on a
    dataset of 65 million ions.
    """
    return _CorrelationFields(data)


class _CorrelationFields(Mapping):
    """`epos_correlation_fields`'s mapping; see there."""

    def __init__(self, data: EposData) -> None:
        self._get = {
            "x": lambda: data.x,
            "y": lambda: data.y,
            "z": lambda: data.z,
            "det_x": lambda: data.det_x,
            "det_y": lambda: data.det_y,
            "multiplicity": lambda: data.mult,
            "pslep": lambda: _forward_fill_first_ion(data.pslep, data.ipp),
            "detector_radius": lambda: np.hypot(data.det_x, data.det_y),
            "voltage": lambda: data.v_dc,
            "mass": lambda: data.m_n,
            "tof": lambda: data.tof,
        }

    def __getitem__(self, name: str) -> np.ndarray:
        return self._get[name]()

    def __iter__(self):
        return iter(self._get)

    def __len__(self) -> int:
        return len(self._get)
