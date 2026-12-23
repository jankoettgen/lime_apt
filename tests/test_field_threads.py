"""The charge state ratio on threads, and the field's maps in one pass (issue #91).

`charge_state_ratios` goes over the blocks of whole events on a thread pool, assigns each block's
ions once for all its binnings, and combines the blocks in block order; the groups of the first
pass are kept for the errors' second as far as memory allows, the rest computed again. None of it
may change a bit: compared with `np.array_equal` (NaN equal to NaN) and dtypes against the frozen
code before #91 (`tests/frozen_field.py`), for 1, 2 and 8 threads, blocks of 1, 97 and 1000 ions
and the default, with an event selection, a background, bounds and bins without counts, and
events larger than a block (the cut moves to the event's end, so an event is never split).
"""

from __future__ import annotations

import itertools
import threading

import frozen_field as F
import numpy as np
import pytest

import lime_apt.analysis.event_ratio as event_ratio_module
import lime_apt.analysis.field as field_module
import lime_apt.core.threads as threads_module
from lime_apt.analysis.charge_states import charge_state_pairs
from lime_apt.analysis.field import (
    SidebandBackground,
    charge_state_ratio,
    charge_state_ratios,
    compute_field_maps,
    field_map,
    field_map_plan,
    field_projection_map,
    field_projection_map_plan,
)
from lime_apt.core.events import EVENT_BLOCK, event_blocks
from lime_apt.core.pairs import Cancelled
from lime_apt.core.projection import Projection
from lime_apt.io.rrng import RrngData

AL_HIGH, AL_LOW = (13.4, 13.6), (26.9, 27.1)
BACKGROUND = SidebandBackground(width=0.2, gap=0.05)
BLOCKS = (1, 97, 1000, EVENT_BLOCK)
THREADS = (1, 2, 8)


def _ranges():
    return RrngData(
        species_names=["Al", "O"],
        species_colors=[None, None],
        species_composition=[(("Al", 1),), (("O", 1),)],
        n_atoms=np.array([1, 1], dtype=np.int64),
        range_lower=np.array([AL_HIGH[0], 15.9, AL_LOW[0]]),  # sorted, as `read_rrng` gives them
        range_upper=np.array([AL_HIGH[1], 16.1, AL_LOW[1]]),
        range_species=np.array([0, 1, 0], dtype=np.int64),
        overlaps=[],
    )


def _pair():
    return next(p for p in charge_state_pairs(_ranges()) if p.element == "Al")


def _dataset(seed=0, n_events=1500):
    """Events of 1 to 5 ions and a few of 150 and 1200 ions (larger than the blocks of 97 and 1000:
    `event_blocks` then makes a block of the event's own size). Masses: the two Al peaks, their
    sidebands, O and a flat background; ions exactly on range and sideband bounds."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 6, size=n_events)
    sizes[[100, 700]] = 150
    sizes[1200] = 1200
    n = int(sizes.sum())
    event = np.repeat(np.arange(n_events, dtype=np.int64), sizes)
    kind = rng.choice(5, size=n, p=[0.3, 0.06, 0.1, 0.14, 0.4])
    m_n = np.empty(n)
    m_n[kind == 0] = rng.uniform(*AL_LOW, size=(kind == 0).sum())
    m_n[kind == 1] = rng.uniform(*AL_HIGH, size=(kind == 1).sum())
    m_n[kind == 2] = rng.uniform(26.6, 27.4, size=(kind == 2).sum())  # sidebands of Al+ and the peak
    m_n[kind == 3] = rng.uniform(13.1, 13.9, size=(kind == 3).sum())
    m_n[kind == 4] = rng.uniform(10.0, 30.0, size=(kind == 4).sum())
    on_bounds = rng.choice(n, size=40, replace=False)
    m_n[on_bounds] = rng.choice([13.4, 13.6, 26.9, 27.1, 26.65, 26.85, 27.15, 27.35], size=40)
    m_n = m_n.astype(np.float32)
    det = rng.normal(0.0, 12.0, size=(2, n)).astype(np.float32)
    xyz = rng.normal(0.0, 20.0, size=(3, n)).astype(np.float32)
    return m_n, event, det, xyz


def _equal(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    return a == b or (np.isnan(a) and np.isnan(b))


def assert_same_ratio(new, old):
    for name in old.__dataclass_fields__:
        assert _equal(getattr(new, name), getattr(old, name)), name


def _bins_of(event, seed, n_bins):
    """A bin per ion (-1 for a few: an event selection), from a seeded table by event."""
    table = np.random.default_rng(seed).integers(-1, n_bins, size=int(event.max()) + 1)

    def bins(start, stop):
        return table[event[start:stop]]

    return bins


@pytest.fixture
def blocks(monkeypatch, request):
    size = request.param
    monkeypatch.setattr(field_module, "EVENT_BLOCK", size)
    monkeypatch.setattr(F, "EVENT_BLOCK", size)
    return size


_OLD: dict = {}


def _old(key, compute):
    if key not in _OLD:
        _OLD[key] = compute()
    return _OLD[key]


@pytest.mark.parametrize("blocks", BLOCKS, indirect=True)
@pytest.mark.parametrize("n_threads", THREADS)
@pytest.mark.parametrize("background", [None, BACKGROUND], ids=["net", "background"])
def test_several_binnings_on_threads_are_bit_identical_to_the_frozen_code(blocks, n_threads, background):
    m_n, event, _, _ = _dataset()
    ranges, pair = _ranges(), _pair()
    binnings = [(None, 1, 0), (_bins_of(event, 1, 7), 7, 30), (_bins_of(event, 2, 400), 400, 3)]
    new = charge_state_ratios(m_n, event, ranges, pair, binnings, background=background, n_threads=n_threads)
    for (bins, n_bins, min_counts), result in zip(binnings, new, strict=True):
        old = _old(
            ("binnings", blocks, background is None, n_bins),
            lambda b=bins, n=n_bins, c=min_counts: F.charge_state_ratio(
                m_n, event, ranges, pair, b, n, c, background=background
            ),
        )
        assert_same_ratio(result, old)
    # bins without counts, bounds and values all occur
    many = new[2]
    assert many.valid.any() and many.bound.any() and (~many.valid & ~many.bound).any()


@pytest.mark.parametrize("blocks", (97,), indirect=True)
@pytest.mark.parametrize("keep", [True, False, "partly"])
@pytest.mark.parametrize("background", [None, BACKGROUND], ids=["net", "background"])
def test_kept_and_recomputed_groups_give_the_same_bits(monkeypatch, blocks, keep, background):
    m_n, event, _, _ = _dataset(seed=5)
    ranges, pair = _ranges(), _pair()
    bins = _bins_of(event, 3, 50)
    assigned = []
    real = field_module._range_index

    def counted(values, ranges_):
        assigned.append(values.size)
        return real(values, ranges_)

    monkeypatch.setattr(field_module, "_range_index", counted)
    keep_groups = keep
    if keep == "partly":
        # memory for the threads and for the groups of a few blocks only
        largest = max(stop - start for start, stop in event_blocks(event, blocks))
        per_thread = field_module.FIELD_BYTES_PER_ION + field_module.FIELD_BYTES_PER_ION_AND_BINNING
        monkeypatch.setattr(event_ratio_module, "memory_reserve_bytes", lambda: 0)
        monkeypatch.setattr(event_ratio_module, "free_memory_bytes", lambda: 2 * per_thread * largest + 3000)
        keep_groups = None
    new = charge_state_ratios(
        m_n, event, ranges, pair, [(bins, 50, 3)], background=background, n_threads=2, keep_groups=keep_groups
    )[0]
    old = F.charge_state_ratio(m_n, event, ranges, pair, bins, 50, 3, background=background)
    assert_same_ratio(new, old)
    n_blocks = len(list(event_blocks(event, blocks)))
    second = len(assigned) - n_blocks
    if keep is True:
        assert second == 0
    elif keep is False:
        assert second == n_blocks
    else:
        assert 0 < second < n_blocks


def test_short_memory_falls_back_to_one_thread_and_no_kept_groups_with_the_same_result(monkeypatch, caplog):
    m_n, event, _, _ = _dataset(seed=7)
    ranges, pair = _ranges(), _pair()
    bins = _bins_of(event, 4, 20)
    monkeypatch.setattr(field_module, "EVENT_BLOCK", 500)
    monkeypatch.setattr(F, "EVENT_BLOCK", 500)
    old = F.charge_state_ratio(m_n, event, ranges, pair, bins, 20, 3)
    # less free than the reserve: one thread, and not one group kept
    reserve = threads_module.memory_reserve_bytes()
    monkeypatch.setattr(threads_module, "free_memory_bytes", lambda: reserve // 2)
    monkeypatch.setattr(event_ratio_module, "free_memory_bytes", lambda: reserve // 2)
    passes = []
    real = field_module._range_index
    monkeypatch.setattr(field_module, "_range_index", lambda v, r: passes.append(1) or real(v, r))
    with caplog.at_level("INFO", logger="lime_apt.core.threads"):
        new = charge_state_ratio(m_n, event, ranges, pair, bins, 20, 3)
    assert_same_ratio(new, old)
    assert "charge state ratio: 1 thread(s)" in caplog.text
    assert len(passes) == 2 * len(list(event_blocks(event, 500)))


@pytest.mark.parametrize("n_threads", THREADS)
def test_cancel_ends_early_between_blocks(monkeypatch, n_threads):
    m_n, event, _, _ = _dataset(seed=9)
    monkeypatch.setattr(field_module, "EVENT_BLOCK", 50)
    n_blocks = len(list(event_blocks(event, 50)))
    cancel = threading.Event()
    calls = []
    table = _bins_of(event, 6, 10)

    def bins(start, stop):
        calls.append(start)
        if len(calls) == 3:
            cancel.set()
        return table(start, stop)

    with pytest.raises(Cancelled):
        charge_state_ratio(m_n, event, _ranges(), _pair(), bins, 10, 3, cancel)
    # blocks already handed to the pool may run; nothing after them
    assert len(calls) <= 3 + 2 * n_threads < n_blocks


@pytest.mark.parametrize("n_threads", (1, 8))
def test_the_maps_of_the_worker_in_one_pass_are_those_computed_alone(monkeypatch, n_threads):
    """Whole measurement, course, detector map and a side view at an angle, with an event
    selection (NaN detector coordinates / `keep`) and a background: one `compute_field_maps`
    against the frozen `field_map` / `field_projection_map` of each."""
    m_n, event, (det_x, det_y), (x, y, z) = _dataset(seed=11)
    monkeypatch.setattr(field_module, "EVENT_BLOCK", 997)
    monkeypatch.setattr(F, "EVENT_BLOCK", 997)
    ranges, pair = _ranges(), _pair()
    selected = (event % 4 != 0)
    zero = np.where(selected, 0.0, np.nan)
    sel_x = np.where(selected, det_x, np.nan)
    sel_y = np.where(selected, det_y, np.nan)
    side = Projection("side", 37.0)

    def keep(start, stop):
        return selected[start:stop]

    for background in (None, BACKGROUND):
        planned = [
            field_map_plan(event, zero, zero, 1000.0, 1, 0),
            field_map_plan(event, zero, zero, 1000.0, 20, 100),
            field_map_plan(event, sel_x, sel_y, 8.0, 3, 30),
            field_projection_map_plan(event, x, y, z, side, 5.0, 30, keep=keep),
        ]
        compute_field_maps(m_n, event, ranges, pair, planned, background=background, n_threads=n_threads)
        old = [
            F.field_map(m_n, event, zero, zero, ranges, pair, 1000.0, 1, 0, background=background),
            F.field_map(m_n, event, zero, zero, ranges, pair, 1000.0, 20, 100, background=background),
            F.field_map(m_n, event, sel_x, sel_y, ranges, pair, 8.0, 3, 30, background=background),
            F.field_projection_map(m_n, event, x, y, z, ranges, pair, side, 5.0, 30, keep=keep, background=background),
        ]
        for p, o in zip(planned, old, strict=True):
            for name in ("x_edges", "y_edges", "h_edges", "v_edges"):
                if hasattr(o, name):
                    assert _equal(getattr(p.layout, name), getattr(o, name)), name
            assert_same_ratio(p.layout.result, o.result)


def test_field_map_and_field_projection_map_are_still_the_frozen_ones():
    m_n, event, (det_x, det_y), (x, y, z) = _dataset(seed=13)
    ranges, pair = _ranges(), _pair()
    assert_same_ratio(
        field_map(m_n, event, det_x, det_y, ranges, pair, 6.0, 2, 30).result,
        F.field_map(m_n, event, det_x, det_y, ranges, pair, 6.0, 2, 30).result,
    )
    top = Projection("top")
    assert_same_ratio(
        field_projection_map(m_n, event, x, y, z, ranges, pair, top, 4.0, 30).result,
        F.field_projection_map(m_n, event, x, y, z, ranges, pair, top, 4.0, 30).result,
    )


def test_blocks_end_at_event_boundaries_so_no_event_is_split():
    """The premise of combining blocks: `event_blocks` never cuts an event, also where an event
    is larger than the block size."""
    _, event, _, _ = _dataset()
    for size in BLOCKS:
        bounds = list(event_blocks(event, size))
        assert bounds[0][0] == 0 and bounds[-1][1] == event.size
        for (_, stop), (start, _) in itertools.pairwise(bounds):
            assert stop == start and event[stop - 1] != event[stop]
