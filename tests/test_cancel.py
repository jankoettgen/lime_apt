"""Cancelling the block-wise analyses between two blocks (issue #46).

A `threading.Event` passed as `cancel` makes `EventMixingControl` and the analyses built on it raise
`Cancelled` at the next block once it is set. Not set -- or not given -- changes nothing: the
results are bit-identical. The hashes of the analyses of issue #44 (`issue44/hashes.py`) are the
acceptance check on a real dataset; the tests here use small blocks, so that a computation really
has blocks to be stopped between. The analyses that count the flag's queries run on one thread
(`n_threads=1`): on several, the thread pool queries the flag too, before every block it starts
(`core.threads.ordered_map`), and how many queries a block costs then depends on the timing of the
threads. Stopping on threads is tested in `test_saxey_parallel.py` (issue #68).
"""

import threading

import numpy as np
import pytest

from lime_apt.analysis import correlation as corr
from lime_apt.analysis import detector as det
from lime_apt.core import pairs as pr
from lime_apt.core.pairs import Cancelled, EventMixingControl, event_pairs

BLOCK = 40


class _CancelAfter:
    """A stand-in for the cancel event that says "set" from its `after`-th query on: the flag is
    queried once per block, so this stops a computation after a known number of blocks."""

    def __init__(self, after: int) -> None:
        self.after = after
        self.queries = 0

    def is_set(self) -> bool:
        self.queries += 1
        return self.queries > self.after


@pytest.fixture
def small_blocks(monkeypatch):
    """Blocks of `BLOCK` pairs everywhere (`EventMixingControl`'s default and the Saxey loop)."""
    monkeypatch.setattr(EventMixingControl.__init__, "__defaults__", (BLOCK,))
    monkeypatch.setattr(corr, "CONTROL_BLOCK", BLOCK)


def _dataset(n_events=400, seed=3):
    rng = np.random.default_rng(seed)
    mult = rng.choice([1, 2, 3, 4], size=n_events, p=[0.3, 0.4, 0.2, 0.1]).astype(np.uint32)
    event = np.repeat(np.arange(n_events), mult)
    n = event.size
    m_n = rng.uniform(1.0, 60.0, n).astype(np.float32)
    det_x = rng.uniform(-30, 30, n).astype(np.float32)
    det_y = rng.uniform(-30, 30, n).astype(np.float32)
    mult_per_ion = np.repeat(mult, mult)
    i, j = event_pairs(mult_per_ion, event)
    return m_n, det_x, det_y, event, i, j


def _equal(a, b) -> bool:
    return all(
        np.array_equal(getattr(a, name), getattr(b, name), equal_nan=True)
        if isinstance(getattr(a, name), np.ndarray)
        else getattr(a, name) == getattr(b, name)
        for name in a.__dataclass_fields__
    )


def test_control_stops_at_the_next_block_once_the_flag_is_set(small_blocks):
    _, _, _, event, i, j = _dataset()
    assert i.size > 6 * BLOCK
    flag = threading.Event()
    control = EventMixingControl(event, i, j, 100, np.random.default_rng(0), cancel=flag)
    blocks = control.real_blocks()
    next(blocks)
    next(blocks)
    flag.set()  # between the second and the third block
    with pytest.raises(Cancelled):
        next(blocks)


def test_control_stops_inside_a_mix_and_between_mixes(small_blocks):
    _, _, _, event, i, j = _dataset()
    flag = threading.Event()
    control = EventMixingControl(event, i, j, 100, np.random.default_rng(0), cancel=flag)
    mixes = control.control_mixes(3)
    first = next(mixes)
    taken = [next(first), next(first)]
    assert len(taken) == 2
    flag.set()  # in the middle of a mix
    with pytest.raises(Cancelled):
        next(first)

    flag.clear()
    control = EventMixingControl(event, i, j, 100, np.random.default_rng(0), cancel=flag)
    mixes = control.control_mixes(3)
    for _ in next(mixes):
        pass
    flag.set()  # after a whole mix, before the next one is drawn
    with pytest.raises(Cancelled):
        next(mixes)


def test_a_flag_set_before_the_start_stops_the_constructor(small_blocks):
    _, _, _, event, i, j = _dataset()
    flag = threading.Event()
    flag.set()
    with pytest.raises(Cancelled):
        EventMixingControl(event, i, j, 100, np.random.default_rng(0), cancel=flag)


def test_saxey_significance_stops_in_the_middle_and_is_otherwise_bit_identical(small_blocks):
    m_n, _, _, event, i, j = _dataset()
    kwargs = {"bin_width": 2.0, "mass_range": (0.0, 60.0), "mixes": 3, "seed": 5, "n_threads": 1}
    plain = corr.saxey_correlation_significance(m_n, event, i, j, **kwargs)

    # The flag is queried once per block; a full run needs this many queries.
    counter = _CancelAfter(10**9)
    with_flag = corr.saxey_correlation_significance(m_n, event, i, j, cancel=counter, **kwargs)
    assert _equal(plain, with_flag)
    assert _equal(plain, corr.saxey_correlation_significance(m_n, event, i, j, cancel=threading.Event(), **kwargs))
    assert counter.queries > 20

    midway = _CancelAfter(counter.queries // 2)
    with pytest.raises(Cancelled):
        corr.saxey_correlation_significance(m_n, event, i, j, cancel=midway, **kwargs)
    assert counter.queries // 2 < midway.queries < counter.queries  # stopped part-way, at once


def test_saxey_histogram_stops_between_blocks_and_is_otherwise_bit_identical(small_blocks):
    m_n, _, _, _, i, j = _dataset()
    plain = corr.saxey_histogram(m_n, i, j, bin_width=2.0, mass_range=(0.0, 60.0))
    assert _equal(plain, corr.saxey_histogram(m_n, i, j, bin_width=2.0, mass_range=(0.0, 60.0), cancel=threading.Event()))
    midway = _CancelAfter(3)
    with pytest.raises(Cancelled):
        corr.saxey_histogram(m_n, i, j, bin_width=2.0, mass_range=(0.0, 60.0), cancel=midway, n_threads=1)
    assert midway.queries == 4  # the fourth block was refused, none after it


def test_pair_correlation_stops_in_the_middle_and_is_otherwise_bit_identical(small_blocks):
    _, det_x, det_y, event, i, j = _dataset()
    kwargs = {"bins": 30, "mixes": 3, "seed": 5, "n_threads": 1}
    plain = det.pair_correlation(det_x, det_y, event, i, j, **kwargs)
    counter = _CancelAfter(10**9)
    assert _equal(plain, det.pair_correlation(det_x, det_y, event, i, j, cancel=counter, **kwargs))
    assert _equal(plain, det.pair_correlation(det_x, det_y, event, i, j, cancel=threading.Event(), **kwargs))
    midway = _CancelAfter(counter.queries // 2)
    with pytest.raises(Cancelled):
        det.pair_correlation(det_x, det_y, event, i, j, cancel=midway, **kwargs)
    assert counter.queries // 2 < midway.queries < counter.queries


def test_the_control_pair_set_is_unchanged_by_an_unset_flag(small_blocks):
    _, _, _, event, i, j = _dataset()

    def drawn(**extra):
        control = EventMixingControl(event, i, j, 100, np.random.default_rng(9), **extra)
        return [np.concatenate(part) for part in zip(*control.control_blocks(2), strict=True)]

    plain = drawn()
    flagged = drawn(cancel=threading.Event())
    assert all(np.array_equal(a, b) for a, b in zip(plain, flagged, strict=True))
    assert pr.CONTROL_BLOCK > BLOCK  # the module's own default is untouched by the fixture
