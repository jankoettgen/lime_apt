"""Proxigrams in one pass, on threads (issue #68, phase 3).

`multiplicity_proxigram` and `concentration_proxigram` on explicit edges go over the ions once:
per block the two histograms and the (bin, event) groups, which are kept for the error's second
pass (or, when memory is short, computed again), on a thread pool, combined in block order. The
groups come from a stable sort by bin where the events are in order (`_groups`). None of it may
change a bit: compared with `np.array_equal` (NaN equal to NaN) against frozen copies of the code
before #68 (`_old_*`), for 1, 2 and 8 threads, several block sizes (the block stays
`EVENT_BLOCK`, whole events), both ways of the second pass, with distances exactly on bin edges
and on the upper edge.
"""

import threading

import numpy as np
import pytest

from lime_apt.analysis import event_ratio as event_ratio_module
from lime_apt.analysis import interface as interface_module
from lime_apt.analysis.event_ratio import _groups, histogram_bin_index
from lime_apt.analysis.interface import (
    Plane,
    concentration_proxigram,
    histogram_in_blocks,
    proxigram_blocks,
    proxigram_one_pass,
    signed_distance_to_plane,
)
from lime_apt.analysis.multiplicity import multiplicity_proxigram
from lime_apt.core import events as events_module
from lime_apt.core.pairs import Cancelled

# --- frozen copies of the code before issue #68 -----------------------------------------------


def _old_groups(event, numerator, denominator, bin_index, n_bins):
    z = np.asarray(numerator, dtype=np.float64)
    n = np.ones(event.size) if denominator is None else np.asarray(denominator, dtype=np.float64)
    b = np.zeros(event.size, dtype=np.int64) if bin_index is None else np.asarray(bin_index, np.int64)
    keep = (b >= 0) & (b < n_bins) & ((z != 0) | (n != 0))
    event, z, n, b = event[keep].astype(np.int64), z[keep], n[keep], b[keep]
    if not event.size:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
    span = int(event.max()) - int(event.min()) + 1
    key = b * span + (event - int(event.min()))
    groups, inverse = np.unique(key, return_inverse=True)
    z_group = np.bincount(inverse, weights=z)
    n_group = np.bincount(inverse, weights=n)
    return z_group, n_group, groups // span


def _old_ratio_err(ion_blocks, n_bins):
    """`ratio_over_event_blocks(...).ratio_err` before #68: two passes over the blocks."""

    def groups():
        for event, numerator, denominator, bin_index in ion_blocks():
            yield _old_groups(np.asarray(event), numerator, denominator, bin_index, n_bins)

    z_sum, n_sum, z_sq_sum = np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins)
    n_events = np.zeros(n_bins, dtype=np.intp)
    n_groups = 0
    for z_group, n_group, bin_group in groups():
        np.add.at(z_sum, bin_group, z_group)
        np.add.at(n_sum, bin_group, n_group)
        np.add.at(z_sq_sum, bin_group, z_group**2)
        n_events += np.bincount(bin_group, minlength=n_bins)
        n_groups += bin_group.size
    if n_groups == 0:
        z_sum = n_sum = z_sq_sum = np.bincount(np.zeros(0, np.intp), weights=np.zeros(0), minlength=n_bins)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(n_sum > 0, z_sum / n_sum, np.nan)
        sum_sq = np.zeros(n_bins) if n_groups else z_sq_sum
        for z_group, n_group, bin_group in groups():
            np.add.at(sum_sq, bin_group, (z_group - ratio[bin_group] * n_group) ** 2)
        variance = n_events / (n_events - 1.0) * sum_sq / n_sum**2
    return np.where((n_events >= 2) & (n_sum > 0), np.sqrt(variance), np.nan)


def _old_multiplicity_proxigram(x, y, z, mult, plane, bins, event):
    blocks = proxigram_blocks(event, x.size)

    def distance_blocks():
        for start, stop in blocks:
            yield signed_distance_to_plane(x[start:stop], y[start:stop], z[start:stop], plane), mult[start:stop] > 1, event[start:stop]

    n_ions, edges = histogram_in_blocks(lambda: (d for d, _, _ in distance_blocks()), bins)
    n_multi, _ = histogram_in_blocks(lambda: (d[m] for d, m, _ in distance_blocks()), edges)
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = n_multi / n_ions
    err = _old_ratio_err(lambda: ((e, m, None, histogram_bin_index(d, edges)) for d, m, e in distance_blocks()), edges.size - 1)
    return edges, fraction, n_ions, err


def _old_concentration_proxigram(x, y, z, species_index, target_species, plane, bins, event):
    blocks = proxigram_blocks(event, x.size)

    def ranged_blocks():
        for start, stop in blocks:
            ranged = species_index[start:stop] >= 0
            distance = signed_distance_to_plane(x[start:stop], y[start:stop], z[start:stop], plane)
            yield distance[ranged], species_index[start:stop][ranged], event[start:stop][ranged]

    def is_target(species_r):
        if isinstance(target_species, (list, tuple, np.ndarray)):
            return np.isin(species_r, target_species)
        return species_r == target_species

    n_ions, edges = histogram_in_blocks(lambda: (d for d, _, _ in ranged_blocks()), bins)
    n_target, _ = histogram_in_blocks(lambda: (d[is_target(s)] for d, s, _ in ranged_blocks()), edges)
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = n_target / n_ions
    err = _old_ratio_err(
        lambda: ((e, is_target(s), None, histogram_bin_index(d, edges)) for d, s, e in ranged_blocks()), edges.size - 1
    )
    return edges, fraction, n_ions, err


# --- data -------------------------------------------------------------------------------------

EDGES = np.linspace(-20.0, 20.0, 81)  # 0.5 nm bins, exactly representable


def _ions(n_events=6000, seed=21):
    """Events in order with 1-4 ions; a plane z = 0 with normal (0, 0, 1), so the signed distance
    is z itself: a fifth of the ions exactly on a bin edge, one on the upper edge (20.0), some
    outside; species -2..4."""
    rng = np.random.default_rng(seed)
    mult_ev = rng.choice([1, 1, 2, 3, 4], size=n_events)
    event = np.repeat(np.arange(n_events), mult_ev)
    n = event.size
    mult = np.repeat(mult_ev, mult_ev)
    z = rng.uniform(-24.0, 24.0, n)
    on_edge = rng.random(n) < 0.2
    z[on_edge] = rng.choice(EDGES, on_edge.sum())
    z[0] = 20.0
    x, y = rng.uniform(-30, 30, n), rng.uniform(-30, 30, n)
    species = rng.integers(-2, 5, n)
    plane = Plane(centroid=np.zeros(3), normal=np.array([0.0, 0.0, 1.0]), rms_distance=0.0, singular_values=np.ones(3))
    coords = [c.astype(">f4") for c in (x, y, z)]
    return (*coords, mult, event, species, plane)


def _equal(a, b):
    return a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True)


@pytest.fixture
def block_size(request, monkeypatch):
    size = request.param
    for module in (events_module, event_ratio_module, interface_module):
        monkeypatch.setattr(module, "EVENT_BLOCK", size)
    return size


# --- bit identity ----------------------------------------------------------------------------


@pytest.mark.parametrize("block_size", [2, 97, 1000, 1 << 22], indirect=True)
@pytest.mark.parametrize("n_threads", [1, 2, 8])
@pytest.mark.parametrize("keep_groups", [True, False])
def test_multiplicity_proxigram_is_bit_identical_to_before(monkeypatch, block_size, n_threads, keep_groups):
    x, y, z, mult, event, _, plane = _ions()
    monkeypatch.setattr(interface_module, "thread_count", lambda *args, **kwargs: n_threads)
    monkeypatch.setattr(interface_module, "free_memory_bytes", lambda: (1 << 50) if keep_groups else 0)
    edges, fraction, n_ions, err = _old_multiplicity_proxigram(x, y, z, mult, plane, EDGES, event)
    new = multiplicity_proxigram(x, y, z, mult, plane, bins=EDGES, event=event)
    assert _equal(new.edges, edges) and _equal(new.n_ions, n_ions)
    assert _equal(new.fraction, fraction) and _equal(new.fraction_err, err)
    assert n_ions.sum() < x.size and new.n_ions[-1] > 0  # some outside, the upper edge counted


@pytest.mark.parametrize("block_size", [2, 97, 1 << 22], indirect=True)
@pytest.mark.parametrize("n_threads", [1, 2, 8])
@pytest.mark.parametrize("keep_groups", [True, False])
@pytest.mark.parametrize("target", [1, [0, 3]])
def test_concentration_proxigram_is_bit_identical_to_before(monkeypatch, block_size, n_threads, keep_groups, target):
    x, y, z, _, event, species, plane = _ions()
    monkeypatch.setattr(interface_module, "thread_count", lambda *args, **kwargs: n_threads)
    monkeypatch.setattr(interface_module, "free_memory_bytes", lambda: (1 << 50) if keep_groups else 0)
    edges, fraction, n_ions, err = _old_concentration_proxigram(x, y, z, species, target, plane, EDGES, event)
    new = concentration_proxigram(x, y, z, species, target, plane, bins=EDGES, event=event)
    assert _equal(new.edges, edges) and _equal(new.n_ions, n_ions)
    assert _equal(new.fraction, fraction) and _equal(new.fraction_err, err)


@pytest.mark.parametrize("ordered", [True, False])
def test_groups_by_stable_sort_are_those_of_np_unique(ordered):
    """Non-integer numerators and denominators too: the sums within a group add the same numbers
    in the same order."""
    rng = np.random.default_rng(5)
    for n_bins in (1, 80, 40_000):
        event = np.sort(rng.integers(0, 3000, 20_000)) if ordered else rng.integers(0, 3000, 20_000)
        numerator = rng.normal(1.0, 0.7, event.size) * (rng.random(event.size) < 0.7)
        denominator = rng.normal(2.0, 0.5, event.size) * (rng.random(event.size) < 0.9)
        bins = rng.integers(-3, n_bins + 3, event.size)
        for den, b in ((None, bins), (denominator, bins), (denominator, None)):
            new = _groups(event, numerator, den, b, n_bins)
            old = _old_groups(event, numerator, den, b, n_bins)
            assert all(_equal(a, c) for a, c in zip(new, old, strict=True))


# --- the second pass when memory is short -----------------------------------------------------


def _count_groups(monkeypatch):
    calls = []
    groups = interface_module._groups

    def counting(*args, **kwargs):
        calls.append(1)
        return groups(*args, **kwargs)

    monkeypatch.setattr(interface_module, "_groups", counting)
    return calls


@pytest.mark.parametrize("block_size", [500], indirect=True)
def test_short_memory_falls_back_to_two_passes_with_the_same_result(monkeypatch, block_size):
    x, y, z, mult, event, _, plane = _ions()
    n_blocks = len(proxigram_blocks(event, x.size))
    calls = _count_groups(monkeypatch)
    monkeypatch.setattr(interface_module, "free_memory_bytes", lambda: 1 << 50)
    kept = multiplicity_proxigram(x, y, z, mult, plane, bins=EDGES, event=event)
    assert len(calls) == n_blocks  # one pass
    calls.clear()
    # less free than the reserve plus one group per ion: the groups are computed again
    monkeypatch.setattr(interface_module, "free_memory_bytes", lambda: 4 * 2**30 + interface_module.PROXIGRAM_GROUP_BYTES * x.size)
    again = multiplicity_proxigram(x, y, z, mult, plane, bins=EDGES, event=event)
    assert len(calls) == 2 * n_blocks
    for f in ("edges", "n_ions", "fraction", "fraction_err"):
        assert _equal(getattr(again, f), getattr(kept, f))


def test_cancel_ends_a_proxigram_early():
    x, y, z, mult, event, _, plane = _ions()
    blocks = [(k, min(k + 100, x.size)) for k in range(0, x.size, 100)]
    cancel = threading.Event()
    seen = []

    def block_values(start, stop):
        seen.append(start)
        cancel.set()
        d = signed_distance_to_plane(x[start:stop], y[start:stop], z[start:stop], plane)
        return d, mult[start:stop] > 1, event[start:stop]

    with pytest.raises(Cancelled):
        proxigram_one_pass(blocks, block_values, EDGES, n_threads=2, cancel=cancel)
    assert len(seen) <= 2


@pytest.mark.parametrize("kind", ["multiplicity", "concentration"])
def test_each_block_distance_is_computed_once(monkeypatch, kind):
    """The distances of a block are computed once (with enough memory), not once per pass (four
    before #68: two histograms, two passes of the error). Counted through names that were there
    before, so this runs on the code before the change too."""
    from lime_apt.analysis import multiplicity as multiplicity_module

    for module in (events_module, event_ratio_module, interface_module):
        monkeypatch.setattr(module, "EVENT_BLOCK", 1000)
    x, y, z, mult, event, species, plane = _ions()
    n_blocks = len(proxigram_blocks(event, x.size))
    calls = []
    distance = interface_module.signed_distance_to_plane

    def counting(*args, **kwargs):
        calls.append(1)
        return distance(*args, **kwargs)

    for module in (interface_module, multiplicity_module):
        monkeypatch.setattr(module, "signed_distance_to_plane", counting)
    if hasattr(interface_module, "free_memory_bytes"):
        monkeypatch.setattr(interface_module, "free_memory_bytes", lambda: 1 << 50)
    if kind == "multiplicity":
        multiplicity_proxigram(x, y, z, mult, plane, bins=EDGES, event=event)
    else:
        concentration_proxigram(x, y, z, species, 1, plane, bins=EDGES, event=event)
    assert len(calls) == n_blocks, (len(calls), n_blocks)
