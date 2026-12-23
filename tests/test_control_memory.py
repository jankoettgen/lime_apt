"""Event-mixing control in blocks (issue #44): same numbers as before, bounded memory.

`EventMixingControl` walks the real and the control pairs in blocks of fixed size instead of
building whole per-pair arrays. The reference below is the all-at-once construction it replaced
(one mix drawn as partners, then every own position, then every partner position); the blocked
version has to reproduce it exactly, whatever the block size, and has to leave the generator in
the same state. The memory tests bound the peak of NumPy allocations (`tracemalloc`) of the
analyses that use it.
"""

import tracemalloc

import numpy as np
import pytest

from lime_apt.analysis import correlation, detector
from lime_apt.analysis.correlation import (
    saxey_correlation_significance,
    saxey_histogram,
)
from lime_apt.analysis.detector import pair_correlation
from lime_apt.core import pairs as pairs_module
from lime_apt.core.pairs import (
    EventMixingControl,
    _draw_partner_events,
    event_pairs,
    event_starts,
)
from lime_apt.core.threads import MAX_THREADS_VARIABLE


def _reference_partner_events(sizes, window, rng):
    """`_draw_partner_events` as it was before issue #44: all events of a multiplicity at once."""
    partner = np.full(sizes.size, -1, dtype=np.int64)
    multi = np.flatnonzero(sizes >= 2)
    multi_mult = sizes[multi]
    for m in np.unique(multi_mult):
        rank = np.flatnonzero(multi_mult == m)
        lo = np.searchsorted(rank, rank - window, side="left")
        hi = np.searchsorted(rank, rank + window, side="right")
        n_candidates = hi - lo - 1
        has = n_candidates > 0
        own = np.arange(rank.size)
        pick = lo[has] + rng.integers(0, n_candidates[has])
        pick += pick >= own[has]
        partner[multi[rank[has]]] = multi[rank[pick]]
    return partner


def _dataset(n_events, seed):
    rng = np.random.default_rng(seed)
    mult = rng.choice([1, 2, 3, 4, 6], size=n_events, p=[0.35, 0.3, 0.2, 0.1, 0.05])
    event = np.repeat(np.arange(n_events), mult)
    n = event.size
    peaks = np.array([13.5, 27.0, 29.0, 58.0, 60.0, 121.0])
    m_n = (rng.choice(peaks, n) + rng.normal(0, 0.05, n)).astype(np.float32)
    det_x = rng.uniform(-40, 40, n).astype(np.float32)
    det_y = rng.uniform(-40, 40, n).astype(np.float32)
    return m_n, det_x, det_y, np.repeat(mult, mult), event


def _reference_control_pairs(event, i, window, rng):
    """One mix built all at once, as before issue #44: `(a, b, used, n_without_partner)`."""
    starts, sizes = event_starts(event)
    partner = _reference_partner_events(sizes, window, rng)
    pair_event = event[i]
    pair_partner = partner[pair_event]
    used = pair_partner >= 0
    own = pair_event[used]
    other = pair_partner[used]
    a = starts[own] + rng.integers(0, sizes[own])
    b = starts[other] + rng.integers(0, sizes[other])
    n_without_partner = int(np.count_nonzero(partner[np.unique(pair_event)] < 0))
    return a, b, used, n_without_partner


@pytest.mark.parametrize("block_size", [1, 7, 1000, 10**9])
def test_blocked_control_pairs_reproduce_the_all_at_once_construction(block_size):
    _, _, _, mult, event = _dataset(600, seed=1)
    i, j = event_pairs(mult, event)

    rng_ref = np.random.default_rng(5)
    rng_new = np.random.default_rng(5)
    refs = [_reference_control_pairs(event, i, 20, rng_ref) for _ in range(3)]

    control = EventMixingControl(event, i, j, 20, rng_new, block_size=block_size)
    np.testing.assert_array_equal(control.used_mask(), refs[0][2])
    assert control.n_without_partner == refs[0][3]
    assert control.n_real == np.count_nonzero(refs[0][2])
    for k, mix in enumerate(control.control_mixes(3)):
        blocks = list(mix)
        a = np.concatenate([b[0] for b in blocks]) if blocks else np.empty(0, np.int64)
        b = np.concatenate([b[1] for b in blocks]) if blocks else np.empty(0, np.int64)
        np.testing.assert_array_equal(a, refs[k][0])
        np.testing.assert_array_equal(b, refs[k][1])
        assert all(blk[0].size <= block_size for blk in blocks)
    # both generators have drawn exactly the same numbers
    assert rng_new.bit_generator.state == rng_ref.bit_generator.state


@pytest.mark.parametrize("block_size", [1, 13, 10**9])
def test_real_blocks_are_the_real_pairs_with_a_partner(block_size):
    _, _, _, mult, event = _dataset(400, seed=2)
    i, j = event_pairs(mult, event)
    control = EventMixingControl(event, i, j, 3, np.random.default_rng(0), block_size=block_size)
    used = control.used_mask()
    blocks = list(control.real_blocks())
    np.testing.assert_array_equal(np.concatenate([b[0] for b in blocks]), i[used])
    np.testing.assert_array_equal(np.concatenate([b[1] for b in blocks]), j[used])


def test_control_without_any_pair_is_empty():
    mult = np.ones(10, dtype=np.uint32)
    event = np.arange(10)
    i, j = event_pairs(mult, event)
    control = EventMixingControl(event, i, j, 5, np.random.default_rng(0))
    assert control.n_real == 0 and control.n_without_partner == 0
    assert list(control.real_blocks()) == [] and list(control.control_blocks(4)) == []


def _small_blocks(monkeypatch, size):
    defaults = list(EventMixingControl.__init__.__defaults__)
    defaults[-1] = size
    monkeypatch.setattr(EventMixingControl.__init__, "__defaults__", tuple(defaults))
    monkeypatch.setattr(correlation, "CONTROL_BLOCK", size)
    monkeypatch.setattr(pairs_module, "CONTROL_BLOCK", size)


def test_saxey_significance_does_not_depend_on_the_block_size(monkeypatch):
    m_n, _, _, mult, event = _dataset(3000, seed=3)
    i, j = event_pairs(mult, event)
    kwargs = {"bin_width": 1.0, "mass_range": (0.0, 150.0), "window": 10, "mixes": 4, "seed": 9}
    whole = saxey_correlation_significance(m_n, event, i, j, **kwargs)
    _small_blocks(monkeypatch, 977)
    blocked = saxey_correlation_significance(m_n, event, i, j, **kwargs)
    for name in ("edges", "real_hist", "control_hist", "excess", "significance"):
        np.testing.assert_array_equal(getattr(blocked, name), getattr(whole, name), err_msg=name)
    assert blocked.real_hist.dtype == whole.real_hist.dtype == np.float32
    assert blocked.n_events_without_partner == whole.n_events_without_partner
    assert blocked.n_pairs_excluded == whole.n_pairs_excluded


def test_saxey_histogram_by_blocks_equals_the_symmetrized_pair_list(monkeypatch):
    m_n, _, _, mult, event = _dataset(2000, seed=4)
    i, j = event_pairs(mult, event)
    _small_blocks(monkeypatch, 501)
    result = saxey_histogram(m_n, i, j, bin_width=1.0, mass_range=(0.0, 150.0))
    edges = np.linspace(0.0, 150.0, 151)
    expected, _, _ = np.histogram2d(
        np.r_[m_n[i], m_n[j]], np.r_[m_n[j], m_n[i]], bins=[edges, edges]
    )
    np.testing.assert_array_equal(result.counts, expected.astype(np.float32))


def test_pair_correlation_does_not_depend_on_the_block_size(monkeypatch):
    _, det_x, det_y, mult, event = _dataset(3000, seed=5)
    i, j = event_pairs(mult, event)
    cases = [{"bins": 40}, {"bins": np.linspace(0, 90, 31)}, {"bins": 25, "multiplicity_range": (2, 3)}]
    wholes = [pair_correlation(det_x, det_y, event, i, j, window=10, mixes=3, seed=2, **kw) for kw in cases]
    _small_blocks(monkeypatch, 611)
    for kw, whole in zip(cases, wholes, strict=True):
        blocked = pair_correlation(det_x, det_y, event, i, j, window=10, mixes=3, seed=2, **kw)
        for name in ("bin_edges", "g", "g_err", "real_hist", "control_hist"):
            np.testing.assert_array_equal(getattr(blocked, name), getattr(whole, name), err_msg=name)
        assert blocked.n_events_without_partner == whole.n_events_without_partner
        assert blocked.n_pairs_excluded == whole.n_pairs_excluded


def _peak_bytes(function):
    """Peak of NumPy/Python allocations made while `function` runs (inputs allocated before)."""
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        function()
        return tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()


def test_control_peak_memory_is_bounded_by_the_block_not_by_pairs_or_mixes(monkeypatch):
    """The bound is on the calling thread's own allocations: `tracemalloc` counts only what Python
    allocates in this process, never other programs' memory, but it adds up every thread of it. With
    several threads the peak is the number of blocks in flight at once, and that depends on how the
    scheduler interleaves them (`ordered_map` hands up to 2 * n_threads blocks ahead): on this
    machine 6.5 to 8.5 MB for the same call without load, a ratio of ten mixes to one of up to 1.15
    -- the margin below -- and more under load. One thread has no interleaving: the peak repeats to
    within 200 bytes (measurement script outside the repository). The memory of the threaded walk is a
    function of the thread count (`pair_thread_count`), not of this property."""
    monkeypatch.setenv(MAX_THREADS_VARIABLE, "1")
    m_n, det_x, det_y, mult, event = _dataset(120_000, seed=6)
    i, j = event_pairs(mult, event)
    assert i.size > 200_000
    block = 1 << 14
    _small_blocks(monkeypatch, block)
    bins = np.linspace(0, 100, 41)
    # a first call pays for one-time costs (caches, lazy imports) that would inflate one reading
    saxey_correlation_significance(m_n, event, i, j, bin_width=1.0, mass_range=(0.0, 150.0), mixes=1)
    pair_correlation(det_x, det_y, event, i, j, bins, mixes=1)

    saxey = {
        mixes: _peak_bytes(
            lambda mixes=mixes: saxey_correlation_significance(
                m_n, event, i, j, bin_width=1.0, mass_range=(0.0, 150.0), mixes=mixes
            )
        )
        for mixes in (1, 10)
    }
    pair = {
        mixes: _peak_bytes(lambda mixes=mixes: pair_correlation(det_x, det_y, event, i, j, bins, mixes=mixes))
        for mixes in (1, 10)
    }
    # The all-at-once construction needed ~60-80 bytes per real pair for a mix (~25 MB here, 10
    # mixes or 1). Now: per-event work arrays (starts, sizes, the partner draw's transients:
    # ~40 bytes per event) plus a few block-sized arrays.
    per_event_bytes = 40 * int(event.max())
    limit = per_event_bytes + 200 * block + 2_000_000  # ~10 MB; before: ~25 MB
    assert saxey[10] < limit, (saxey, limit)
    assert pair[10] < limit, (pair, limit)
    # ten mixes cost no more memory than one
    assert saxey[10] < 1.15 * saxey[1] + 200_000, saxey
    assert pair[10] < 1.15 * pair[1] + 200_000, pair


def test_event_pairs_peak_memory_is_a_small_multiple_of_its_result():
    _, _, _, mult, event = _dataset(150_000, seed=7)
    result = {}

    def run():
        result["ij"] = event_pairs(mult, event)

    peak = _peak_bytes(run)
    i, j = result["ij"]
    assert i.dtype == j.dtype == np.int32
    # result (8 bytes per pair) + parts (4) + one gap's int64 `flatnonzero` transient (<= 8)
    assert peak < 20 * i.size + 2_000_000, (peak, i.size)


def test_pairs_module_exposes_the_block_size():
    assert pairs_module.CONTROL_BLOCK >= 1 << 16
    assert detector.CONTROL_MIXES == pairs_module.CONTROL_MIXES


@pytest.mark.parametrize("block_size", [1, 5, 10**9])
def test_partner_draw_in_blocks_equals_the_all_at_once_draw(monkeypatch, block_size):
    _, _, _, _, event = _dataset(2000, seed=8)
    _, sizes = event_starts(event)
    monkeypatch.setattr(pairs_module, "CONTROL_BLOCK", block_size)
    for window in (1, 4, 100):
        rng_ref, rng_new = np.random.default_rng(3), np.random.default_rng(3)
        expected = _reference_partner_events(sizes, window, rng_ref)
        got = _draw_partner_events(sizes, window, rng_new)
        assert got.dtype == np.int32
        np.testing.assert_array_equal(got, expected)
        assert rng_new.bit_generator.state == rng_ref.bit_generator.state


def test_event_starts_dtype_and_values():
    _, _, _, _, event = _dataset(300, seed=9)
    starts, sizes = event_starts(event)
    small_starts, small_sizes = event_starts(event, np.int32)
    assert starts.dtype == sizes.dtype == np.int64
    assert small_starts.dtype == small_sizes.dtype == np.int32
    np.testing.assert_array_equal(small_starts, starts)
    np.testing.assert_array_equal(small_sizes, sizes)
    assert sizes.sum() == event.size
    empty_starts, empty_sizes = event_starts(event[:0])
    assert empty_starts.size == empty_sizes.size == 0
