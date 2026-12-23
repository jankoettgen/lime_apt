"""One curve per feature in one pass over the ions (isosurface mode, issue #109, follow-up).

The union curve and the curve of every selected feature are the same ions binned by different
distances. They used to be computed one after the other, each with its own pass over all ions (for
122 million ions: 12 s each); now one pass over the blocks of ions fills every histogram
(`lime_apt.analysis.isosurface.multiplicity_feature_proxigrams`, on `event_ratio.ratios_in_blocks`).

What is checked:

* every curve is **bit for bit** what a pass of its own (`proxigram_one_pass`, written out here
  independently of the code under test) gives -- also over several blocks, with the memory short (the
  second pass computes the groups again) and with a different number of threads;
* the ions are read once for all curves (`proxigram_blocks` is called once, `Grid.to_index` once per
  block), where one curve per pass called them once per curve;
* the memory of a thread per ion grows by the groups of every extra curve (`proxigram_bytes_per_ion`).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import synthetic_isosurface as synth

from lime_apt.analysis import event_ratio
from lime_apt.analysis import interface as interface_module
from lime_apt.analysis import isosurface as iso
from lime_apt.analysis.interface import (
    histogram_bin_index,
    proxigram_blocks,
    proxigram_one_pass,
)
from lime_apt.analysis.multiplicity import multiplicity_counts

# Wide enough that every ion near the cut edges of one feature is within the range of the others' distances
# too: with +-12 nm the ions near the cut voxels of feature 3 lay out of range for features 1 and 2, and a
# `cut` mask taken from the wrong curve went unnoticed (mutation check).
EDGES = np.arange(-30.0, 30.0 + 0.25, 0.5)


def _data(seed=1):
    """Two spheres of PME 0.8 (and species 0 at 0.7) in a box of PME 0.4, as the view's tests have."""
    centres = np.array([[16.3, 24.2, 24.6], [35.1, 23.8, 24.3], [24.0, 8.0, 10.0]])
    radii = np.array([9.0, 6.0, 5.5])

    def inside(p):
        return (np.linalg.norm(p[:, None, :] - centres[None], axis=2) < radii).any(axis=1)

    ions, mult, event, position = synth._events((48.0, 48.0, 48.0), inside, 0.8, 0.4, 3.0, seed, 0.3)
    data = synth.Synthetic(*ions.T, mult, event, position, centres[0], radii[0], np.array([48.0] * 3), 0.8, 0.4)
    return data


def _features(data, min_voxels=10):
    counts = multiplicity_counts(data.x, data.y, data.z, data.mult, 2.0)
    field, valid = iso.isosurface_field(counts.multi_volume, counts.count_volume, 5, 2.0, 2.0, 4.0)
    grid = iso.Grid((counts.x_edges, counts.y_edges, counts.z_edges))
    labels, features = iso.find_features(field, valid, 0.6, grid, counts.count_volume, "above", min_voxels,
                                         numerator_volume=counts.multi_volume)  # fmt: skip
    return field, valid, grid, labels, features


def _distances(field, valid, grid, labels, selections):
    return [iso.SignedDistance.build(field, valid, 0.6, grid, labels, selected, "above") for selected in selections]


def _reference(distance, data, numerator_of, counted_of, exclude_cut):
    """One curve by a pass of its own: what `_feature_proxigram` did before the one-pass version
    (the same steps, written out here) -- `(n_ions, n_numerator, ratio_err)`."""
    x, y, z, event = np.asarray(data.x), np.asarray(data.y), np.asarray(data.z), np.asarray(data.event)

    def block_values(start, stop):
        d = distance.at(x[start:stop], y[start:stop], z[start:stop])
        keep = np.isfinite(d)
        if exclude_cut:
            keep &= ~distance.cut_at(x[start:stop], y[start:stop], z[start:stop])
        keep &= distance.valid_at(x[start:stop], y[start:stop], z[start:stop])
        if counted_of is not None:
            keep &= counted_of(start, stop)
        return d[keep], numerator_of(start, stop)[keep], event[start:stop][keep]

    return proxigram_one_pass(proxigram_blocks(event, x.size), block_values, EDGES)


def _same_bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.fixture
def small_blocks(monkeypatch):
    """Blocks of some thousand ions, so that the synthetic data has many of them."""
    monkeypatch.setattr(interface_module, "EVENT_BLOCK", 4096)


SELECTIONS = [(1, 2, 3), (1,), (2,), (3,)]  # the union, then one feature each


@pytest.mark.parametrize("exclude_cut", [False, True])
@pytest.mark.parametrize("n_threads", [1, 3])
def test_every_curve_is_what_a_pass_of_its_own_gives_bit_for_bit(small_blocks, exclude_cut, n_threads):
    data = _data()
    field, valid, grid, labels, features = _features(data)
    assert len(features) == 3
    distances = _distances(field, valid, grid, labels, SELECTIONS)
    assert len(proxigram_blocks(np.asarray(data.event), data.x.size)) > 5
    cuts = [int(d.cut.sum()) for d in distances]
    assert len(set(cuts)) > 1 and 0 in cuts and max(cuts) > 0, f"the cut masks must differ between the curves: {cuts}"
    many = iso.multiplicity_feature_proxigrams(
        distances, data.x, data.y, data.z, data.mult, EDGES, event=data.event, exclude_cut=exclude_cut, n_threads=n_threads
    )
    assert len(many) == 4
    for distance, curve in zip(distances, many):
        n_ions, n_multi, err = _reference(distance, data, lambda s, e: data.mult[s:e] > 1, None, exclude_cut)
        assert _same_bits(curve.n_ions, n_ions) and _same_bits(curve.fraction_err, err)
        with np.errstate(divide="ignore", invalid="ignore"):
            assert _same_bits(curve.fraction, n_multi / n_ions)
        assert _same_bits(curve.edges, EDGES)
    assert np.isfinite(many[0].fraction).sum() > 20  # curves with something in them, not empty ones
    # the single-curve function is the same code with one distance
    one = iso.multiplicity_feature_proxigram(
        distances[1], data.x, data.y, data.z, data.mult, EDGES, event=data.event, exclude_cut=exclude_cut
    )
    assert _same_bits(one.fraction_err, many[1].fraction_err) and _same_bits(one.n_ions, many[1].n_ions)


def test_the_concentration_curves_are_what_a_pass_of_their_own_gives_bit_for_bit(small_blocks):
    data = _data()
    species = synth.with_species(data, seed=9)
    field, valid, grid, labels, _ = _features(data)
    distances = _distances(field, valid, grid, labels, SELECTIONS)
    many = iso.concentration_feature_proxigrams(
        distances, data.x, data.y, data.z, species, 0, EDGES, event=data.event, n_threads=2
    )
    for distance, curve in zip(distances, many):
        n_ions, n_target, err = _reference(
            distance, data, lambda s, e: np.isin(species[s:e], [0]), lambda s, e: species[s:e] >= 0, False
        )
        assert _same_bits(curve.n_ions, n_ions) and _same_bits(curve.fraction_err, err)
        with np.errstate(divide="ignore", invalid="ignore"):
            assert _same_bits(curve.fraction, n_target / n_ions)
    one = iso.concentration_feature_proxigram(
        distances[2], data.x, data.y, data.z, species, 0, EDGES, event=data.event
    )
    assert _same_bits(one.fraction_err, many[2].fraction_err)


def test_the_same_bits_when_the_memory_is_short(small_blocks, monkeypatch):
    """Little free memory: no groups are kept, the second pass computes them again from the ions."""
    data = _data()
    field, valid, grid, labels, _ = _features(data)
    distances = _distances(field, valid, grid, labels, SELECTIONS)
    kwargs = {"event": data.event, "n_threads": 2}
    plenty = iso.multiplicity_feature_proxigrams(distances, data.x, data.y, data.z, data.mult, EDGES, **kwargs)
    monkeypatch.setattr(event_ratio, "free_memory_bytes", lambda: 1)
    short = iso.multiplicity_feature_proxigrams(distances, data.x, data.y, data.z, data.mult, EDGES, **kwargs)
    for a, b in zip(plenty, short):
        assert _same_bits(a.fraction_err, b.fraction_err) and _same_bits(a.n_ions, b.n_ions)
        assert _same_bits(a.fraction, b.fraction)


@pytest.mark.parametrize("memory", ["plenty", "short"])
def test_the_ions_are_read_once_for_all_curves(small_blocks, monkeypatch, memory):
    """`proxigram_blocks` (the pass over the ion blocks) once, and the voxel index of the ions once per
    block -- not once per curve and block. The second pass of the error (`ratios_in_blocks`) takes the
    groups kept from the first while the free memory allows, and computes them again where it does
    not: with plenty of memory once per block, with the memory short once per block and pass, also
    then not per curve, and the same curves (issue #129: under Linux 162 instead of 81, since the
    machine had less free memory than the reserve; it took the memory of the system the test ran on)."""
    free = 1 << 50 if memory == "plenty" else 0
    monkeypatch.setattr(event_ratio, "free_memory_bytes", lambda: free)
    per_block = 1 if memory == "plenty" else 2
    data = _data()
    field, valid, grid, labels, _ = _features(data)
    distances = _distances(field, valid, grid, labels, SELECTIONS)
    n_blocks = len(proxigram_blocks(np.asarray(data.event), data.x.size))
    passes, indexed = [], []
    original_blocks, original_index = iso.proxigram_blocks, iso.Grid.to_index
    monkeypatch.setattr(iso, "proxigram_blocks", lambda *a, **k: passes.append(1) or original_blocks(*a, **k))
    monkeypatch.setattr(iso.Grid, "to_index", lambda self, *a, **k: indexed.append(1) or original_index(self, *a, **k))
    together = iso.multiplicity_feature_proxigrams(distances, data.x, data.y, data.z, data.mult, EDGES, event=data.event, n_threads=1)
    assert len(passes) == 1
    assert len(indexed) == per_block * n_blocks, f"{len(indexed)} index computations for {n_blocks} blocks and {len(distances)} curves"
    passes.clear()
    indexed.clear()
    for distance, curve in zip(distances, together, strict=True):  # one curve at a time: one pass each, as before
        (alone,) = iso.multiplicity_feature_proxigrams(
            [distance], data.x, data.y, data.z, data.mult, EDGES, event=data.event, n_threads=1
        )
        for f in dataclasses.fields(curve):
            np.testing.assert_array_equal(np.asarray(getattr(alone, f.name)), np.asarray(getattr(curve, f.name)))
    assert len(passes) == len(distances) and len(indexed) == per_block * len(distances) * n_blocks


def test_the_memory_of_a_thread_grows_by_the_groups_of_every_extra_curve():
    one = iso.proxigram_bytes_per_ion(1)
    assert one == interface_module.PROXIGRAM_BYTES_PER_ION  # one curve: the estimate of `proxigram_one_pass`
    for curves in (2, 4, 7):
        assert iso.proxigram_bytes_per_ion(curves) - one == (curves - 1) * interface_module.PROXIGRAM_GROUP_BYTES


def test_the_threads_are_chosen_for_that_memory(small_blocks, monkeypatch):
    """`ratios_in_blocks` gets the per-ion memory of all curves: with the memory short, a thread
    fewer for more curves."""
    data = _data()
    field, valid, grid, labels, _ = _features(data)
    distances = _distances(field, valid, grid, labels, SELECTIONS)
    asked = []

    def spy(per_thread_bytes, fixed_bytes=0, **kwargs):
        asked.append(per_thread_bytes)
        return 1

    monkeypatch.setattr(event_ratio, "thread_count", spy)
    block = max(stop - start for start, stop in proxigram_blocks(np.asarray(data.event), data.x.size))
    for n in (1, 4):
        iso.multiplicity_feature_proxigrams(
            distances[:n], data.x, data.y, data.z, data.mult, EDGES, event=data.event
        )
    assert asked == [iso.proxigram_bytes_per_ion(1) * block, iso.proxigram_bytes_per_ion(4) * block]


def test_with_little_free_memory_there_are_fewer_threads_than_without(monkeypatch):
    """Real block size (2**22 ions) and the app's real per-ion estimate, 2 GiB free, 1 GiB of it
    reserved: four curves (the union and three features) get the threads that fit in the other GiB,
    and no more -- fewer than one curve would get."""
    from lime_apt.core import events, threads

    monkeypatch.setattr(threads, "free_memory_bytes", lambda: 2 << 30)
    monkeypatch.setattr(threads, "memory_reserve_bytes", lambda *a: 1 << 30)
    monkeypatch.setattr(threads.os, "cpu_count", lambda: 64)  # the cores are not what limits here
    room = (2 << 30) - (1 << 30)
    chosen = {}
    for curves in (1, 4, 7):
        per_thread = iso.proxigram_bytes_per_ion(curves) * events.EVENT_BLOCK
        n = threads.thread_count(per_thread, max_threads=64, log_choice=False)
        chosen[curves] = n
        assert n == max(1, room // per_thread)
        assert n == 1 or n * per_thread <= room, f"{curves} curves: {n} threads of {per_thread / 2**20:.0f} MiB > {room / 2**20:.0f} MiB"
    assert chosen[1] > chosen[4] >= chosen[7] >= 1, chosen
    assert chosen[4] == 2  # 4 x (32 + 3 x 24) B x 4 Mi ions = 416 MiB each; two fit in 1 GiB


def test_with_little_free_memory_the_kept_groups_are_dropped_and_computed_again(small_blocks, monkeypatch):
    """After the first pass the groups of the blocks are kept for the second one only as far as the
    free memory less the reserve and the threads' share allows: with none left, every block is
    computed again (same numbers), with plenty, none is."""
    data = _data()
    field, valid, grid, labels, _ = _features(data)
    distances = _distances(field, valid, grid, labels, SELECTIONS)
    n_blocks = len(proxigram_blocks(np.asarray(data.event), data.x.size))
    assert n_blocks > 5
    block = max(stop - start for start, stop in proxigram_blocks(np.asarray(data.event), data.x.size))
    per_thread = iso.proxigram_bytes_per_ion(len(distances)) * block
    reserve = 1 << 30
    monkeypatch.setattr(event_ratio, "memory_reserve_bytes", lambda *a: reserve)
    second_pass = []
    original = event_ratio.ordered_map

    def spy(function, items, *args):
        second_pass.append(len(items))
        return original(function, items, *args)

    monkeypatch.setattr(event_ratio, "ordered_map", spy)

    def run(free):
        monkeypatch.setattr(event_ratio, "free_memory_bytes", lambda: free)
        second_pass.clear()
        out = iso.multiplicity_feature_proxigrams(
            distances, data.x, data.y, data.z, data.mult, EDGES, event=data.event, n_threads=1
        )
        return out, second_pass[1]  # blocks the second pass has to compute again

    short, again_short = run(reserve + per_thread)  # exactly the thread's share: nothing left for groups
    plenty, again_plenty = run(reserve + per_thread + (64 << 30))
    assert again_short == n_blocks
    assert again_plenty == 0
    for a, b in zip(short, plenty, strict=True):
        assert _same_bits(a.n_ions, b.n_ions) and _same_bits(a.fraction, b.fraction) and _same_bits(a.fraction_err, b.fraction_err)


def test_cancel_stops_the_pass(small_blocks):
    import threading

    from lime_apt.core.pairs import Cancelled

    data = _data()
    field, valid, grid, labels, _ = _features(data)
    distances = _distances(field, valid, grid, labels, SELECTIONS)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        iso.multiplicity_feature_proxigrams(
            distances, data.x, data.y, data.z, data.mult, EDGES, event=data.event, cancel=cancel
        )


def test_curves_that_have_no_ions_are_empty_like_before(small_blocks):
    """A distance field no ion falls into the range of (edges far from every distance)."""
    data = _data()
    field, valid, grid, labels, _ = _features(data)
    distances = _distances(field, valid, grid, labels, SELECTIONS[:2])
    far = np.arange(500.0, 510.0, 1.0)
    many = iso.multiplicity_feature_proxigrams(distances, data.x, data.y, data.z, data.mult, far, event=data.event)
    for distance, curve in zip(distances, many):
        n_ions, _n, err = _reference_far(distance, data, far)
        assert curve.n_ions.sum() == 0 and _same_bits(curve.n_ions, n_ions) and _same_bits(curve.fraction_err, err)


def _reference_far(distance, data, edges):
    x, y, z, event = np.asarray(data.x), np.asarray(data.y), np.asarray(data.z), np.asarray(data.event)

    def block_values(start, stop):
        d = distance.at(x[start:stop], y[start:stop], z[start:stop])
        keep = np.isfinite(d) & distance.valid_at(x[start:stop], y[start:stop], z[start:stop])
        return d[keep], (data.mult[start:stop] > 1)[keep], event[start:stop][keep]

    return proxigram_one_pass(proxigram_blocks(event, x.size), block_values, edges)


def test_histogram_bin_index_is_what_the_pass_bins_with():
    """The one-pass code takes its bins from `histogram_bin_index` as `proxigram_one_pass` does."""
    edges = np.arange(-12.0, 12.0 + 0.25, 0.5)
    values = np.array([-12.0, -11.99, 0.0, 11.99, 12.0, 12.01, np.nan])
    assert histogram_bin_index(values, edges).tolist() == [0, 0, 24, 47, 47, -1, -1]
