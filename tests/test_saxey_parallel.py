"""Saxey histograms and pair correlation on threads (issue #68, Saxey and pair correlation).

The blocks of real and control pairs are counted on a thread pool (`EventMixingControl.count_real`,
`count_mixes`, `core.threads.ordered_map`) and added in block order; the random numbers of the
event-mixing control stay on the calling thread, in the same order. The result must not change by
a single bit. Compared, with `np.array_equal` (NaN equal to NaN), against frozen copies of the code
before (`_old_*` below), for 1, 2 and 8 threads and several block sizes; with events of more than
256 ions too, where the own positions of a mix are drawn twice instead of kept as `uint8`.
"""

import threading

import numpy as np
import pytest
from fast_histogram_helpers import import_fast_histogram

from lime_apt.analysis.correlation import (
    saxey_correlation_significance,
    saxey_histogram,
)
from lime_apt.analysis.detector import pair_correlation
from lime_apt.core import pairs as pairs_module
from lime_apt.core.pairs import Cancelled, EventMixingControl, event_pairs

# --- frozen copies of the code before -------------------------------------------------------------


def _old_event_starts(event):
    n = event.size
    if n == 0:
        return np.empty(0, np.int32), np.empty(0, np.int32)
    starts = np.flatnonzero(np.r_[True, event[1:] != event[:-1]]).astype(np.int32, copy=False)
    sizes = np.empty_like(starts)
    sizes[:-1] = starts[1:] - starts[:-1]
    sizes[-1] = n - starts[-1]
    return starts, sizes


def _old_draw_partner_events(sizes, window, rng, block=1 << 22):
    partner = np.full(sizes.size, -1, dtype=np.int32)
    multi = np.flatnonzero(sizes >= 2).astype(np.int32)
    multi_mult = sizes[multi]
    for m in np.unique(multi_mult):
        rank = np.flatnonzero(multi_mult == m).astype(np.int32)
        for first in range(0, rank.size, block):
            at = rank[first : first + block]
            lo = np.searchsorted(rank, at - window, side="left")
            hi = np.searchsorted(rank, at + window, side="right")
            n_candidates = hi - lo - 1
            has = n_candidates > 0
            own = np.arange(first, first + at.size)
            pick = lo[has] + rng.integers(0, n_candidates[has])
            pick += pick >= own[has]
            partner[multi[at[has]]] = multi[rank[pick]]
    return partner


def _old_clone_generator(rng):
    clone = np.random.Generator(type(rng.bit_generator)())
    clone.bit_generator.state = rng.bit_generator.state
    return clone


class _OldControl:
    """`EventMixingControl` before (without `cancel`): real blocks, and per mix two passes over the
    blocks, the own positions drawn on a copy of `rng` and again with `rng` itself."""

    def __init__(self, event, i, j, window, rng, block_size=1 << 22):
        self._event, self._i, self._j = np.asarray(event), np.asarray(i), np.asarray(j)
        self._window, self._rng, self._block = window, rng, max(int(block_size), 1)
        self._starts, self._sizes = _old_event_starts(self._event)
        self._partner = _old_draw_partner_events(self._sizes, window, rng)
        has_pair = np.zeros(self._sizes.size, dtype=bool)
        n_real = 0
        for sl in self._slices():
            pair_event = self._event[self._i[sl]]
            has_pair[pair_event] = True
            n_real += int(np.count_nonzero(self._partner[pair_event] >= 0))
        self.n_real = n_real
        self.n_without_partner = int(np.count_nonzero(has_pair & (self._partner < 0)))

    def _slices(self):
        for start in range(0, self._i.size, self._block):
            yield slice(start, start + self._block)

    def real_blocks(self):
        for sl in self._slices():
            keep = self._partner[self._event[self._i[sl]]] >= 0
            yield self._i[sl][keep], self._j[sl][keep]

    def _events_with_partner(self, sl):
        pair_event = self._event[self._i[sl]]
        pair_partner = self._partner[pair_event]
        keep = pair_partner >= 0
        return pair_event[keep], pair_partner[keep]

    def _mix_blocks(self):
        rng_own = self._rng
        rng_partner = _old_clone_generator(rng_own)
        for sl in self._slices():
            own, _ = self._events_with_partner(sl)
            rng_partner.integers(0, self._sizes[own])
        for sl in self._slices():
            own, other = self._events_with_partner(sl)
            a = self._starts[own] + rng_own.integers(0, self._sizes[own])
            b = self._starts[other] + rng_partner.integers(0, self._sizes[other])
            yield a, b
        rng_own.bit_generator.state = rng_partner.bit_generator.state

    def control_mixes(self, mixes):
        for mix in range(max(mixes, 1)):
            if mix:
                self._partner = None
                self._partner = _old_draw_partner_events(self._sizes, self._window, self._rng)
            yield self._mix_blocks()


def _old_add_saxey_pairs(acc, m_n, i, j, lo, hi, n_bins, block=1 << 22):
    histogram2d = import_fast_histogram().histogram2d  # skips the test where Smart App Control blocks it

    for start in range(0, i.size, block):
        sl = slice(start, start + block)
        acc += histogram2d(m_n[i[sl]], m_n[j[sl]], bins=n_bins, range=[[lo, hi], [lo, hi]])


def _old_saxey_histogram(m_n, i, j, bin_width, mass_range, block=1 << 22):
    """`saxey_histogram` before: `(counts, edges)`."""
    lo, hi = mass_range
    n_bins = round((hi - lo) / bin_width)
    acc = np.zeros((n_bins, n_bins))
    _old_add_saxey_pairs(acc, np.asarray(m_n), np.asarray(i), np.asarray(j), lo, hi, n_bins, block)
    return (acc + acc.T).astype(np.float32), np.linspace(lo, hi, n_bins + 1)


def _old_saxey_significance(m_n, event, i, j, bin_width, mass_range, window, mixes, seed, block=1 << 22):
    """`saxey_correlation_significance` before: a dict of its fields."""
    m_n = np.asarray(m_n)
    lo, hi = mass_range
    n_bins = round((hi - lo) / bin_width)
    edges = np.linspace(lo, hi, n_bins + 1)
    control = _OldControl(event, i, j, window, np.random.default_rng(seed), block)
    real_acc = np.zeros((n_bins, n_bins))
    for i_used, j_used in control.real_blocks():
        _old_add_saxey_pairs(real_acc, m_n, i_used, j_used, lo, hi, n_bins, block)
    real_hist = (real_acc + real_acc.T).astype(np.float32)
    ctrl_counts = np.zeros((n_bins, n_bins))
    n_control = 0
    for mix_blocks in control.control_mixes(mixes):
        mix_acc = np.zeros((n_bins, n_bins))
        for a, b in mix_blocks:
            _old_add_saxey_pairs(mix_acc, m_n, a, b, lo, hi, n_bins, block)
            n_control += a.size
        ctrl_counts += (mix_acc + mix_acc.T).astype(np.float32)
    real_counts = real_hist.astype(np.float64)
    scale = (control.n_real / n_control) if n_control else 0.0
    expected = scale * ctrl_counts
    excess = real_counts - expected
    variance = scale * (1.0 + scale) * np.maximum(ctrl_counts, 1.0)
    valid = ((real_counts > 0) | (ctrl_counts > 0)) & (variance > 0)
    significance = np.full(excess.shape, np.nan, dtype=np.float64)
    significance[valid] = excess[valid] / np.sqrt(variance[valid])
    return {"edges": edges, "real_hist": real_hist, "control_hist": ctrl_counts, "excess": excess,
            "significance": significance, "n_events_without_partner": control.n_without_partner,
            "n_pairs_excluded": int(np.asarray(i).size - control.n_real)}  # fmt: skip


def _old_pair_correlation(det_x, det_y, event, i, j, bins, window, seed, mixes, multiplicity_range=None, block=1 << 22):
    """`pair_correlation` before: a dict of its fields."""
    det_x, det_y, event, i, j = (np.asarray(a) for a in (det_x, det_y, event, i, j))
    if multiplicity_range is not None:
        low, high = multiplicity_range
        sizes = _old_event_starts(event)[1].astype(np.int64)
        keep = (sizes[event[i]] >= low) & (sizes[event[i]] <= high)
        i, j = i[keep], j[keep]

    def distance(a, b):
        return np.hypot(det_x[a] - det_x[b], det_y[a] - det_y[b])

    control = _OldControl(event, i, j, window, np.random.default_rng(seed), block)
    lowest = highest = None
    for i_used, j_used in control.real_blocks():
        d = distance(i_used, j_used)
        if d.size:
            block_lo, block_hi = d.min(), d.max()
            lowest = block_lo if lowest is None else min(lowest, block_lo)
            highest = block_hi if highest is None else max(highest, block_hi)
    extremes = np.array([] if lowest is None else [lowest, highest], dtype=distance(i[:0], j[:0]).dtype)
    bin_edges = np.histogram_bin_edges(extremes, bins=bins)
    real_hist = np.zeros(bin_edges.size - 1, dtype=np.int64)
    for i_used, j_used in control.real_blocks():
        real_hist += np.histogram(distance(i_used, j_used), bins=bin_edges)[0]
    control_hist = np.zeros(bin_edges.size - 1, dtype=np.int64)
    for mix_blocks in control.control_mixes(mixes):
        for a, b in mix_blocks:
            control_hist += np.histogram(distance(a, b), bins=bin_edges)[0]
    total_real, total_control = real_hist.sum(), control_hist.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(control_hist > 0, (real_hist * total_control) / (control_hist * total_real), np.nan)
        g_err = g * np.sqrt(1.0 / real_hist + 1.0 / control_hist)
    return {"bin_edges": bin_edges, "g": g, "g_err": g_err, "real_hist": real_hist, "control_hist": control_hist,
            "n_events_without_partner": control.n_without_partner, "n_pairs_excluded": int(i.size - control.n_real),
            "multiplicity_range": multiplicity_range}  # fmt: skip


# --- data -------------------------------------------------------------------------------------


def _dataset(n_events=2500, seed=3, large_event=0):
    """Events of 1-6 ions, big-endian float32 fields as `read_epos` gives them; a tenth of the
    masses exactly on a bin edge (whole numbers), detector positions on a 0.5 mm grid in part
    (exact distances on bin edges); `large_event` > 0 adds one event of that many ions."""
    rng = np.random.default_rng(seed)
    mult = rng.choice([1, 2, 3, 4, 6], size=n_events, p=[0.35, 0.3, 0.2, 0.1, 0.05])
    if large_event:
        mult[n_events // 2] = large_event
    event = np.repeat(np.arange(n_events), mult)
    n = event.size
    peaks = np.array([13.5, 27.0, 29.0, 58.0, 60.0, 121.0])
    m_n = rng.choice(peaks, n) + rng.normal(0, 0.05, n)
    on_edge = rng.random(n) < 0.1
    m_n[on_edge] = np.round(m_n[on_edge])
    det_x = rng.uniform(-40, 40, n)
    det_y = rng.uniform(-40, 40, n)
    grid = rng.random(n) < 0.3
    det_x[grid], det_y[grid] = np.round(det_x[grid] * 2) / 2, np.round(det_y[grid] * 2) / 2
    i, j = event_pairs(np.repeat(mult, mult), event)
    return m_n.astype(">f4"), det_x.astype(">f4"), det_y.astype(">f4"), event, i, j


def _equal(a, b):
    return np.array_equal(a, b, equal_nan=True)


def _same(new, old: dict):
    for name, value in old.items():
        got = getattr(new, name)
        if isinstance(value, np.ndarray):
            assert _equal(got, value), name
            assert got.dtype == value.dtype, name
        else:
            assert got == value, name


THREADS = [1, 2, 8]
BLOCKS = [1, 97, 1000, 1 << 22]


# --- the control's walk ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_threads", THREADS)
@pytest.mark.parametrize("block_size", BLOCKS)
@pytest.mark.parametrize("large_event", [0, 300])
def test_count_mixes_yields_the_pairs_of_the_old_walk_and_leaves_the_generator_as_it(n_threads, block_size, large_event):
    _, _, _, event, i, j = _dataset(600, seed=4, large_event=large_event)
    old_rng, new_rng = np.random.default_rng(11), np.random.default_rng(11)
    old = _OldControl(event, i, j, 20, old_rng, block_size)
    new = EventMixingControl(event, i, j, 20, new_rng, block_size)
    old_blocks = [[(a.copy(), b.copy()) for a, b in mix] for mix in old.control_mixes(4)]
    new_blocks = [list(mix) for mix in new.count_mixes(lambda a, b: (a, b), 4, n_threads)]
    assert len(new_blocks) == len(old_blocks) == 4
    for old_mix, new_mix in zip(old_blocks, new_blocks, strict=True):
        assert len(new_mix) == len(old_mix)
        for (a_old, b_old), (a_new, b_new) in zip(old_mix, new_mix, strict=True):
            assert _equal(a_new, a_old) and _equal(b_new, b_old)
            assert a_new.dtype == a_old.dtype and b_new.dtype == b_old.dtype
    assert new_rng.bit_generator.state == old_rng.bit_generator.state  # the same numbers were drawn
    real_old = [(a.copy(), b.copy()) for a, b in old.real_blocks()]
    real_new = list(new.count_real(lambda a, b: (a, b), n_threads))
    assert all(_equal(x, y) for pair_old, pair_new in zip(real_old, real_new, strict=True) for x, y in zip(pair_old, pair_new, strict=True))
    assert (new.n_real, new.n_without_partner) == (old.n_real, old.n_without_partner)


class _RecordingGenerator:
    """A generator that records every draw: on which thread, the bounds and the numbers."""

    def __init__(self, generator, name, log):
        self._generator, self._name, self._log = generator, name, log

    @property
    def bit_generator(self):
        return self._generator.bit_generator

    def integers(self, low, high):
        drawn = self._generator.integers(low, high)
        self._log.append((self._name, threading.get_ident(), np.array(high, copy=True), drawn.copy()))
        return drawn


def _draws(log, name, bound_dtype=None):
    return [(high, drawn) for who, _, high, drawn in log if who == name and (bound_dtype is None or high.dtype == bound_dtype)]


def _same_draws(first, second):
    return len(first) == len(second) and all(
        _equal(h1, h2) and _equal(d1, d2) for (h1, d1), (h2, d2) in zip(first, second, strict=True)
    )


@pytest.mark.parametrize("n_threads", [1, 8])
@pytest.mark.parametrize("large_event", [0, 300])
def test_every_random_number_is_drawn_on_the_calling_thread_in_the_old_order(monkeypatch, n_threads, large_event):
    """The control's random numbers: all on the calling thread, never on the pool. The copy of the
    generator draws exactly the old sequence (per mix the own positions, then the partner
    positions). The generator itself draws the partner tables as before (bounds: candidate
    counts, int64) and, while every event has at most 256 ions, no longer the own positions a
    second time (bounds: event sizes, int32); with a larger event it does, as before. Either way
    it ends in the old state (`test_count_mixes_...`)."""
    module = __import__(__name__)
    _, _, _, event, i, j = _dataset(800, seed=5, large_event=large_event)
    logs = {"old": [], "new": []}
    old_clone, new_clone = _old_clone_generator, pairs_module._clone_generator
    monkeypatch.setattr(module, "_old_clone_generator", lambda g: _RecordingGenerator(old_clone(g), "copy", logs["old"]))
    monkeypatch.setattr(pairs_module, "_clone_generator", lambda g: _RecordingGenerator(new_clone(g), "copy", logs["new"]))
    old = _OldControl(event, i, j, 30, _RecordingGenerator(np.random.default_rng(3), "rng", logs["old"]), 97)
    for mix in old.control_mixes(3):
        for _ in mix:
            pass
    new = EventMixingControl(event, i, j, 30, _RecordingGenerator(np.random.default_rng(3), "rng", logs["new"]), 97)
    for mix in new.count_mixes(lambda a, b: a.size, 3, n_threads):
        for _ in mix:
            pass

    main = threading.get_ident()
    assert all(thread == main for _, thread, _, _ in logs["new"])
    assert len(_draws(logs["old"], "copy")) > 0
    assert _same_draws(_draws(logs["new"], "copy"), _draws(logs["old"], "copy"))
    sizes = pairs_module.event_starts(event)[1]
    # a partner table per mix, drawn per multiplicity
    assert len(_draws(logs["old"], "rng", np.int64)) == 3 * np.unique(sizes[sizes >= 2]).size
    assert _same_draws(_draws(logs["new"], "rng", np.int64), _draws(logs["old"], "rng", np.int64))
    own_again = _draws(logs["new"], "rng", np.int32)
    if large_event:
        assert _same_draws(own_again, _draws(logs["old"], "rng", np.int32))
    else:
        assert own_again == [] and len(_draws(logs["old"], "rng", np.int32)) > 0


# --- Saxey ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("n_threads", THREADS)
@pytest.mark.parametrize("block_size", BLOCKS)
def test_saxey_histogram_is_bit_identical_to_before(monkeypatch, n_threads, block_size):
    m_n, _, _, _, i, j = _dataset(1500, seed=6)
    for bin_width, mass_range in ((1.0, (0.0, 150.0)), (0.5, (10.0, 70.0))):
        counts, edges = _old_saxey_histogram(m_n, i, j, bin_width, mass_range, block_size)
        new = saxey_histogram(m_n, i, j, bin_width=bin_width, mass_range=mass_range, block_size=block_size, n_threads=n_threads)
        assert _equal(new.counts, counts) and new.counts.dtype == counts.dtype
        assert _equal(new.edges, edges)


@pytest.mark.parametrize("n_threads", THREADS)
@pytest.mark.parametrize("block_size", BLOCKS)
@pytest.mark.parametrize("large_event", [0, 300])
def test_saxey_significance_is_bit_identical_to_before(n_threads, block_size, large_event):
    if large_event and block_size == 1:
        pytest.skip("45,000 pairs in blocks of one: minutes, and nothing the other block sizes do not show")
    m_n, _, _, event, i, j = _dataset(1500, seed=7, large_event=large_event)
    kwargs = {"bin_width": 1.0, "mass_range": (0.0, 150.0), "window": 15, "mixes": 3, "seed": 9}
    old = _old_saxey_significance(m_n, event, i, j, block=block_size, **kwargs)
    new = saxey_correlation_significance(m_n, event, i, j, block_size=block_size, n_threads=n_threads, **kwargs)
    _same(new, old)


def test_saxey_significance_with_the_default_blocks_and_threads_is_bit_identical_to_before():
    m_n, _, _, event, i, j = _dataset(4000, seed=8)
    for kwargs in ({"bin_width": 0.5, "mass_range": (0.0, 500.0), "window": 100, "mixes": 10, "seed": 0},
                   {"bin_width": 0.1, "mass_range": (20.0, 70.0), "window": 5, "mixes": 1, "seed": 4}):  # fmt: skip
        _same(saxey_correlation_significance(m_n, event, i, j, **kwargs), _old_saxey_significance(m_n, event, i, j, **kwargs))


def test_saxey_without_pairs():
    m_n, _, _, event, _, _ = _dataset(50, seed=1)
    empty = np.empty(0, np.int32)
    for n_threads in THREADS:
        new = saxey_correlation_significance(m_n, event, empty, empty, bin_width=2.0, mass_range=(0.0, 60.0), n_threads=n_threads)
        _same(new, _old_saxey_significance(m_n, event, empty, empty, 2.0, (0.0, 60.0), 100, 10, 0))
        counts, _ = _old_saxey_histogram(m_n, empty, empty, 2.0, (0.0, 60.0))
        assert _equal(saxey_histogram(m_n, empty, empty, bin_width=2.0, mass_range=(0.0, 60.0), n_threads=n_threads).counts, counts)


# --- g(r) -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("n_threads", THREADS)
@pytest.mark.parametrize("block_size", BLOCKS)
def test_pair_correlation_is_bit_identical_to_before(n_threads, block_size):
    _, det_x, det_y, event, i, j = _dataset(1500, seed=9)
    cases = [{"bins": np.arange(0.0, 113.5, 0.5)}, {"bins": 40}, {"bins": np.linspace(0, 90, 31), "multiplicity_range": (2, 3)}]
    for case in cases:
        old = _old_pair_correlation(det_x, det_y, event, i, j, window=12, seed=2, mixes=3, block=block_size, **case)
        new = pair_correlation(det_x, det_y, event, i, j, window=12, seed=2, mixes=3, block_size=block_size, n_threads=n_threads, **case)
        _same(new, old)


def test_pair_correlation_with_the_default_blocks_and_threads_is_bit_identical_to_before():
    _, det_x, det_y, event, i, j = _dataset(4000, seed=10, large_event=280)
    edges = np.arange(0.0, 114.0, 0.2)
    old = _old_pair_correlation(det_x, det_y, event, i, j, edges, window=100, seed=0, mixes=10)
    _same(pair_correlation(det_x, det_y, event, i, j, edges, window=100, seed=0, mixes=10), old)


# --- cancel between blocks --------------------------------------------------------------------


@pytest.mark.parametrize("n_threads", [2, 8])
def test_a_cancel_on_threads_stops_between_blocks(n_threads):
    """Once the flag is set, no further block starts; the blocks already running end."""
    m_n, det_x, det_y, event, i, j = _dataset(1500, seed=11)
    flag = threading.Event()
    started_after = []
    lock = threading.Lock()
    counted = [0]

    def run(function):
        flag.clear()
        counted[0] = 0
        started_after.clear()
        with pytest.raises(Cancelled):
            function()

    original = pairs_module.EventMixingControl._events_with_partner

    def counting(self, sl):
        with lock:
            counted[0] += 1
            if flag.is_set():
                started_after.append(counted[0])
            if counted[0] == 25:
                flag.set()
        return original(self, sl)

    pairs_module.EventMixingControl._events_with_partner = counting
    try:
        run(lambda: saxey_correlation_significance(m_n, event, i, j, bin_width=1.0, mass_range=(0.0, 150.0),
                                                   mixes=3, cancel=flag, block_size=50, n_threads=n_threads))  # fmt: skip
        assert len(started_after) <= 2 * n_threads + 1, started_after  # at most what was already handed out
        run(lambda: pair_correlation(det_x, det_y, event, i, j, np.linspace(0, 100, 51), mixes=3, cancel=flag,
                                     block_size=50, n_threads=n_threads))  # fmt: skip
        assert len(started_after) <= 2 * n_threads + 1, started_after
    finally:
        pairs_module.EventMixingControl._events_with_partner = original
    with pytest.raises(Cancelled):
        flag.set()
        saxey_histogram(m_n, i, j, bin_width=1.0, mass_range=(0.0, 150.0), cancel=flag, block_size=50, n_threads=n_threads)
