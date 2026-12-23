"""Volume histograms on threads and their cache in the 3D views (issue #68, phase 1).

The voxel counts are counted block by block on a thread pool (`core.histogram.count_volumes`,
`core.threads`); the result must not change by a single bit. Compared, with `np.array_equal`
(NaN equal to NaN), against frozen copies of the implementations before #68 (`_old_*` below),
for 1, 2 and 8 threads and several block sizes, on data with ions exactly on voxel edges and
on the upper bound of the grid. The 3D views keep the counts of their last computation: minimum
occupancy, smoothing, threshold (interface) and profile axis (3D PME) do not count again; a new
key, another dataset, counts again.
"""

import logging
import threading
import time

import numpy as np
import pytest

from lime_apt.analysis.interface import concentration_counts, concentration_volume
from lime_apt.analysis.multiplicity import multiplicity_counts, multiplicity_volume
from lime_apt.core import threads
from lime_apt.core.histogram import count_volumes
from lime_apt.core.pairs import Cancelled

# --- frozen copies of the code before issue #68 -----------------------------------------------


def _old_cube_edges(values, bin_size):
    lo = values.min()
    n_bins = max(int(np.ceil((values.max() - lo) / bin_size)), 1)
    return lo + np.arange(n_bins + 1) * bin_size


def _old_histogramdd_in_blocks(blocks, edges):
    counts = None
    for block in blocks():
        block_counts, _ = np.histogramdd(tuple(block), bins=edges)
        counts = block_counts if counts is None else counts + block_counts
    if counts is None:
        counts, _ = np.histogramdd(tuple(np.zeros(0) for _ in edges), bins=edges)
    return counts


def _old_multiplicity_volume(x, y, z, mult, bin_size, roi=None, min_counts=1):
    """`multiplicity_volume` before #68 (without `event`): returns (edges, count, pme)."""
    x, y, z, mult = (np.asarray(a) for a in (x, y, z, mult))
    if roi is not None:
        (x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi) = roi
        in_roi = (x >= x_lo) & (x <= x_hi) & (y >= y_lo) & (y <= y_hi) & (z >= z_lo) & (z <= z_hi)
        x, y, z, mult = x[in_roi], y[in_roi], z[in_roi], mult[in_roi]
    edges = [_old_cube_edges(x, bin_size), _old_cube_edges(y, bin_size), _old_cube_edges(z, bin_size)]
    block = 1 << 22

    def all_ions():
        for k in range(0, x.size, block):
            yield x[k : k + block], y[k : k + block], z[k : k + block]

    def multi_hit_ions():
        for k in range(0, x.size, block):
            selected = mult[k : k + block] > 1
            yield x[k : k + block][selected], y[k : k + block][selected], z[k : k + block][selected]

    count_volume = _old_histogramdd_in_blocks(all_ions, edges)
    multi_volume = _old_histogramdd_in_blocks(multi_hit_ions, edges)
    with np.errstate(divide="ignore", invalid="ignore"):
        pme_volume = np.where(count_volume >= min_counts, multi_volume / count_volume, np.nan)
    return edges, count_volume, multi_volume, pme_volume


def _old_concentration_volume(x, y, z, species_index, target_species, bin_size, roi=None, min_counts=1):
    """`concentration_volume` before #68: returns (edges, count, target, concentration)."""
    x, y, z, species_index = (np.asarray(a) for a in (x, y, z, species_index))
    if roi is not None:
        (x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi) = roi
        in_roi = (x >= x_lo) & (x <= x_hi) & (y >= y_lo) & (y <= y_hi) & (z >= z_lo) & (z <= z_hi)
        x, y, z, species_index = x[in_roi], y[in_roi], z[in_roi], species_index[in_roi]
    ranged = species_index >= 0
    x_r, y_r, z_r, sp_r = x[ranged], y[ranged], z[ranged], species_index[ranged]
    edges = [_old_cube_edges(x_r, bin_size), _old_cube_edges(y_r, bin_size), _old_cube_edges(z_r, bin_size)]
    count_volume, _ = np.histogramdd((x_r, y_r, z_r), bins=edges)
    if isinstance(target_species, (list, tuple, np.ndarray)):
        target_mask = np.isin(sp_r, target_species)
    else:
        target_mask = sp_r == target_species
    target_volume, _ = np.histogramdd((x_r[target_mask], y_r[target_mask], z_r[target_mask]), bins=edges)
    with np.errstate(divide="ignore", invalid="ignore"):
        concentration = np.where(count_volume >= min_counts, target_volume / count_volume, np.nan)
    return edges, count_volume, target_volume, concentration


# --- data -------------------------------------------------------------------------------------

BIN = 0.5


def _ions(n=20_000, seed=3):
    """Big-endian float32 coordinates as `read_epos` gives them, a quarter of them exactly on a
    voxel edge (multiples of 0.5 from the minimum, exactly representable), the largest exactly
    on the upper bound of the grid; multiplicities 1-3; species -2..4 (-1 unranged, -2
    ambiguous)."""
    rng = np.random.default_rng(seed)
    coords = []
    for lo, span in ((-10.0, 7.0), (2.0, 5.5), (-30.0, 12.0)):
        c = lo + rng.random(n) * span
        on_edge = rng.random(n) < 0.25
        c[on_edge] = lo + BIN * rng.integers(0, int(span / BIN) + 1, on_edge.sum())
        c[0], c[1] = lo, lo + span  # the minimum and the upper bound, exactly
        coords.append(c.astype(">f4"))
    mult = rng.choice([1, 1, 2, 3], size=n).astype(np.int64)
    species = rng.integers(-2, 5, size=n)
    return (*coords, mult, species)


def _equal(a, b):
    return np.array_equal(a, b, equal_nan=True)


# --- the shared building block ---------------------------------------------------------------


@pytest.mark.parametrize("n_threads", [1, 2, 8])
@pytest.mark.parametrize("block_size", [1, 7, 1000, 1 << 21])
def test_count_volumes_equals_one_histogramdd_over_all_ions(n_threads, block_size):
    x, y, z, mult, _ = _ions(3000)
    edges = [_old_cube_edges(c, BIN) for c in (x, y, z)]
    counted = count_volumes(x, y, z, edges, lambda a, b: (None, mult[a:b] > 1), block_size=block_size, n_threads=n_threads)
    whole = np.histogramdd((x, y, z), bins=edges)[0]
    multi = np.histogramdd((x[mult > 1], y[mult > 1], z[mult > 1]), bins=edges)[0]
    assert _equal(counted[0], whole) and _equal(counted[1], multi)
    assert counted[0].sum() == x.size  # the ions on the upper bound are in, as np.histogramdd has them


@pytest.mark.parametrize("n_threads", [1, 2, 8])
@pytest.mark.parametrize("block_size", [1, 333, 1 << 21])
@pytest.mark.parametrize("roi", [None, ((-8.0, -4.5), (2.5, 7.5), (-29.0, -20.0))])
def test_multiplicity_volume_is_bit_identical_to_before(n_threads, block_size, roi):
    x, y, z, mult, _ = _ions()
    edges, count, multi, pme = _old_multiplicity_volume(x, y, z, mult, BIN, roi=roi, min_counts=3)
    counts = multiplicity_counts(x, y, z, mult, BIN, roi=roi, block_size=block_size, n_threads=n_threads)
    for new, old in zip((counts.x_edges, counts.y_edges, counts.z_edges), edges, strict=True):
        assert new.dtype == old.dtype and _equal(new, old)
    assert _equal(counts.count_volume, count) and _equal(counts.multi_volume, multi)
    volume = multiplicity_volume(x, y, z, mult, BIN, roi=roi, min_counts=3)
    assert _equal(volume.pme_volume, pme) and _equal(volume.count_volume, count)


@pytest.mark.parametrize("n_threads", [1, 2, 8])
@pytest.mark.parametrize("block_size", [1, 333, 1 << 21])
@pytest.mark.parametrize("target", [2, [0, 3]])
@pytest.mark.parametrize("roi", [None, ((-8.0, -4.5), (2.5, 7.5), (-29.0, -20.0))])
def test_concentration_volume_is_bit_identical_to_before(n_threads, block_size, target, roi):
    x, y, z, _, species = _ions()
    edges, count, target_count, concentration = _old_concentration_volume(x, y, z, species, target, BIN, roi, 2)
    counts = concentration_counts(x, y, z, species, target, BIN, roi, block_size=block_size, n_threads=n_threads)
    for new, old in zip((counts.x_edges, counts.y_edges, counts.z_edges), edges, strict=True):
        assert new.dtype == old.dtype and _equal(new, old)
    assert _equal(counts.count_volume, count) and _equal(counts.target_volume, target_count)
    assert _equal(concentration_volume(x, y, z, species, target, BIN, roi, 2).concentration, concentration)


def test_concentration_grid_comes_from_the_ranged_ions_only():
    """The extremes are those of the ranged ions, even when an unranged ion lies further out."""
    x, y, z, _, species = _ions(2000)
    x[0], species[0] = x.min() - 3.0, -1  # an unranged ion further out than every ranged one
    edges, *_ = _old_concentration_volume(x, y, z, species, 1, BIN)
    counts = concentration_counts(x, y, z, species, 1, BIN, block_size=64, n_threads=2)
    assert _equal(counts.x_edges, edges[0]) and counts.x_edges[0] > x.min()


def test_concentration_volume_without_ranged_ions_raises_as_before():
    x, y, z, _, species = _ions(500)
    species[:] = -1
    with pytest.raises(ValueError) as old:
        _old_concentration_volume(x, y, z, species, 1, BIN)
    with pytest.raises(ValueError) as new:
        concentration_volume(x, y, z, species, 1, BIN)
    assert str(new.value) == str(old.value)


def test_empty_dataset_counts_as_before():
    empty = np.zeros(0, dtype=">f4")
    edges = [np.array([0.0, 0.5, 1.0])] * 3
    counted = count_volumes(empty, empty, empty, edges, lambda a, b: (None,), n_threads=4)
    assert _equal(counted[0], np.histogramdd((empty, empty, empty), bins=edges)[0])


# --- thread count and order ------------------------------------------------------------------


def test_thread_count_is_bounded_by_cores_and_eight(monkeypatch):
    monkeypatch.delenv("LIME_MAX_THREADS", raising=False)  # the bound of 8, whatever the shell sets
    monkeypatch.setattr(threads, "free_memory_bytes", lambda: 1 << 50)
    monkeypatch.setattr(threads.os, "cpu_count", lambda: 16)
    assert threads.thread_count(1 << 20) == 8
    monkeypatch.setattr(threads.os, "cpu_count", lambda: 3)
    assert threads.thread_count(1 << 20) == 3


def test_thread_count_leaves_four_gib_free_and_is_at_least_one(monkeypatch):
    monkeypatch.delenv("LIME_MAX_THREADS", raising=False)  # the bound of 8, whatever the shell sets
    monkeypatch.setattr(threads.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(threads, "mapped_resident_bytes", lambda: 0)  # no mapped file covers the reserve
    gib = 1 << 30
    monkeypatch.setattr(threads, "free_memory_bytes", lambda: 4 * gib + 3 * gib // 2)  # 1.5 GiB above the reserve
    assert threads.thread_count(gib // 2) == 3
    assert threads.thread_count(gib // 2, fixed_bytes=gib) == 1
    monkeypatch.setattr(threads, "free_memory_bytes", lambda: gib)  # below the reserve
    assert threads.thread_count(gib // 2) == 1
    monkeypatch.setattr(threads, "free_memory_bytes", lambda: None)  # unknown: cores only
    assert threads.thread_count(gib // 2) == 8


def test_thread_count_is_logged_once(monkeypatch, caplog):
    monkeypatch.setattr(threads, "free_memory_bytes", lambda: 1 << 40)
    with caplog.at_level(logging.INFO, logger="lime_apt.core.threads"):
        n = threads.thread_count(1 << 20, purpose="volume histograms")
    records = [r for r in caplog.records if r.name == "lime_apt.core.threads"]
    assert len(records) == 1 and f"volume histograms: {n} thread(s)" in records[0].getMessage()


def test_free_memory_is_read_from_the_operating_system():
    free = threads.free_memory_bytes()
    assert free is not None and 0 < free < 1 << 50


def test_ordered_map_yields_in_item_order_not_in_finishing_order():
    def slow_first(k):
        time.sleep(0.05 if k % 3 == 0 else 0.0)
        return k

    assert list(threads.ordered_map(slow_first, range(20), 8)) == list(range(20))


def test_cancel_starts_no_further_block():
    cancel = threading.Event()
    started = []

    def work(k):
        started.append(k)
        if k == 2:
            cancel.set()
        time.sleep(0.01)
        return k

    with pytest.raises(Cancelled):
        list(threads.ordered_map(work, range(1000), 4, cancel))
    assert len(started) <= 4 + 3  # what was in flight when it was set, nothing after


def test_cancel_ends_a_volume_count_early():
    x, y, z, _mult, _ = _ions(5000)
    edges = [_old_cube_edges(c, BIN) for c in (x, y, z)]
    cancel = threading.Event()
    blocks = []

    def selections(a, b):
        blocks.append(a)
        cancel.set()
        return (None,)

    with pytest.raises(Cancelled):
        count_volumes(x, y, z, edges, selections, block_size=10, n_threads=2, cancel=cancel)
    assert len(blocks) <= 2  # of 500 blocks


def test_an_error_in_a_block_is_raised_and_stops_the_rest():
    started = []

    def work(k):
        started.append(k)
        if k == 1:
            raise RuntimeError("block failed")
        return k

    with pytest.raises(RuntimeError, match="block failed"):
        list(threads.ordered_map(work, range(1000), 2))
    assert len(started) < 10


# --- the caches of the 3D views ---------------------------------------------------------------


def _app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


class _Epos:
    def __init__(self, n=4000):
        self.x, self.y, self.z, self.mult, species = _ions(n)
        self.event = np.repeat(np.arange(n), 1)  # one ion per event: enough for the proxigram
        self.m_n = np.where(species >= 0, 10.0 + 20.0 * species, 1.0)


def _counting(monkeypatch, module, name):
    calls = []
    original = getattr(module, name)

    def counting(*args, **kwargs):
        # the voxel size; the 3D PME tab counts through the 3D PME kernel (issue #147)
        voxel_size = {"multiplicity_counts": lambda: args[4], "compute_pme3d": lambda: args[4].voxel_size}
        calls.append(voxel_size.get(name, lambda: args[5])())
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, counting)
    return calls


def _run(worker):
    results = []
    worker.finished_result.connect(results.append)
    worker.failed.connect(lambda message: results.append(RuntimeError(message)))
    worker.run()
    assert results and not isinstance(results[0], Exception), results
    return results[0]


def _interface_worker(epos, cache, key, *, bin_size=BIN, min_counts=1, sigma=1.0, threshold=0.5):
    from lime_apt.app import interface_view as iv

    return iv.InterfaceWorker(
        epos.x, epos.y, epos.z, iv._FIELD_PME, None, None, -1, epos.mult, bin_size, min_counts, sigma,
        threshold, None, iv.PME_ONLY, 0.5, 5.0, event=epos.event, volume_cache=cache,
        volume_key=key,
    )  # fmt: skip


def test_interface_worker_counts_once_for_min_counts_smoothing_and_threshold(monkeypatch):
    _app()
    from lime_apt.app import interface_view as iv
    from lime_apt.app._result_cache import LastResult

    calls = _counting(monkeypatch, iv, "multiplicity_counts")
    epos, cache = _Epos(), LastResult()
    first = _run(_interface_worker(epos, cache, ("k", BIN)))
    for settings in ({"min_counts": 3}, {"sigma": 2.0}, {"threshold": 0.3}, {}):
        later = _run(_interface_worker(epos, cache, ("k", BIN), **settings))
    assert calls == [BIN]
    # the same field as without a cache, bit for bit
    uncached = _run(_interface_worker(epos, None, None))
    assert _equal(first.field, uncached.field) and _equal(later.field, uncached.field)
    assert len(calls) == 2


def test_interface_worker_counts_again_for_another_key_and_keeps_only_the_last(monkeypatch):
    _app()
    from lime_apt.app import interface_view as iv
    from lime_apt.app._result_cache import LastResult

    calls = _counting(monkeypatch, iv, "multiplicity_counts")
    epos, cache = _Epos(), LastResult()
    _run(_interface_worker(epos, cache, ("k", 0.5), bin_size=0.5))
    _run(_interface_worker(epos, cache, ("k", 1.0), bin_size=1.0))
    _run(_interface_worker(epos, cache, ("k", 0.5), bin_size=0.5))  # replaced: counted again
    assert calls == [0.5, 1.0, 0.5]


def test_pme_worker_counts_once_for_min_counts_and_profile_axis(monkeypatch):
    _app()
    from lime_apt.app import pme_volume_view as pv
    from lime_apt.app._result_cache import LastResult

    calls = _counting(monkeypatch, pv, "compute_pme3d")
    epos, cache = _Epos(), LastResult()
    results = [
        _run(pv.PmeVolumeWorker(epos.x, epos.y, epos.z, epos.mult, BIN, min_counts, axis, volume_cache=cache, volume_key=("k",)))
        for min_counts, axis in ((1, 2), (3, 2), (3, 0), (1, 1))
    ]  # fmt: skip
    assert calls == [BIN]
    uncached = _run(pv.PmeVolumeWorker(epos.x, epos.y, epos.z, epos.mult, BIN, 1, 1))
    assert _equal(results[-1].volume.pme_volume, uncached.volume.pme_volume)
    assert _equal(results[-1].profile.profile, uncached.profile.profile)


class _Dataset:
    """What `_volume_key` reads of a dataset."""

    def __init__(self):
        self.ranges = None
        self.effective_ranges = None


def test_interface_key_ignores_min_counts_smoothing_and_threshold_but_not_voxel_size_or_field():
    _app()
    from test_app import _close_widget

    from lime_apt.app.interface_view import InterfaceView

    view = InterfaceView()
    try:
        view._dataset = _Dataset()  # no bounds: a changed control computes nothing
        key = view._volume_key(None)
        view._min_counts_spin.setValue(view._min_counts_spin.value() + 5)
        view._sigma_spin.setValue(view._sigma_spin.value() + 1.0)
        view._smooth_checkbox.setChecked(not view._smooth_checkbox.isChecked())
        view._threshold_spin.setValue(0.3)
        assert view._volume_key(None) == key
        assert view._volume_key(((0, 1), (0, 1), (0, 1))) != key
        view._bin_size_spin.setValue(view._bin_size_spin.value() + 1.0)
        assert view._volume_key(None) != key
        other = _Dataset()
        view._dataset = other
        assert view._volume_key(None) != key  # another dataset
    finally:
        _close_widget(view)


def test_pme_key_ignores_min_counts_and_axis_and_set_dataset_clears():
    _app()
    from test_app import _close_widget

    from lime_apt.app.pme_volume_view import PmeVolumeView

    view = PmeVolumeView()
    try:
        view._dataset = _Dataset()
        key = view._volume_key()
        view._min_counts_spin.setValue(view._min_counts_spin.value() + 5)
        view._axis_combo.setCurrentIndex((view._axis_combo.currentIndex() + 1) % view._axis_combo.count())
        assert view._volume_key() == key
        view._volume_cache.put(key, "counts")
        assert view._volume_cache.get(key) == "counts"
        view.set_dataset(_Dataset())  # not shown: computes nothing, but forgets the counts
        assert view._volume_cache.get(key) is None
    finally:
        _close_widget(view)


def test_last_result_keeps_one_entry():
    from lime_apt.app._result_cache import IdentityKey, LastResult

    cache, a, b = LastResult(), object(), object()
    cache.put((IdentityKey(a), 1.0), "first")
    assert cache.get((IdentityKey(a), 1.0)) == "first"
    assert cache.get((IdentityKey(b), 1.0)) is None  # another dataset, even if equal by value
    cache.put((IdentityKey(a), 2.0), "second")
    assert cache.get((IdentityKey(a), 1.0)) is None and cache.get((IdentityKey(a), 2.0)) == "second"


def _real_dataset(tmp_path):
    from synthetic import make_epos_file

    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    rng = np.random.default_rng(0)
    path = tmp_path / "d.epos"
    make_epos_file(path, rng.choice([1, 2, 3], size=4000, p=[0.6, 0.3, 0.1]), seed=0)
    return Dataset(name="d", epos=read_epos(path), ranges=None)


def _wait_for_new_result(app, view, before, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        worker = view._worker
        if worker is not None and worker is not before and not worker.isRunning() and view._last_result is not None:
            app.processEvents()
            return worker
        time.sleep(0.01)
    raise AssertionError("no new result")


@pytest.mark.parametrize("view_name", ["interface", "pme"])
def test_in_the_view_a_threshold_or_axis_change_does_not_count_again(monkeypatch, tmp_path, view_name):
    app = _app()
    from test_app import _close_widget, _showing

    from lime_apt.app import interface_view as iv
    from lime_apt.app import pme_volume_view as pv

    module, name = (iv, "multiplicity_counts") if view_name == "interface" else (pv, "compute_pme3d")
    calls = _counting(monkeypatch, module, name)
    view = iv.InterfaceView() if view_name == "interface" else pv.PmeVolumeView()
    try:
        _showing(view)
        view.set_dataset(_real_dataset(tmp_path))
        worker = _wait_for_new_result(app, view, None)
        if view_name == "interface":
            view._threshold_spin.setValue(view._threshold_spin.value() - 0.05)
        else:
            view._axis_combo.setCurrentIndex((view._axis_combo.currentIndex() + 1) % view._axis_combo.count())
        worker = _wait_for_new_result(app, view, worker)
        assert len(calls) == 1
        view._bin_size_spin.setValue(view._bin_size_spin.value() + 1.0)  # another voxel size counts again
        _wait_for_new_result(app, view, worker)
        assert len(calls) == 2
    finally:
        _close_widget(view)


RRNG = """[Ions]
Number=2
Ion1=Al
Ion2=Ni
[Ranges]
Number=2
Range1=5.0000 35.0000 Vol:0.01661 Al:1 Color:FF0000
Range2=45.0000 75.0000 Vol:0.01094 Ni:1 Color:00FF00
"""


def _concentration_worker(epos, ranges, cache, key, target, threshold=0.5):
    from lime_apt.app import interface_view as iv

    return iv.InterfaceWorker(
        epos.x, epos.y, epos.z, iv._FIELD_CONCENTRATION, epos.m_n, ranges, target, epos.mult, BIN, 1, 1.0,
        threshold, None, iv.PME_ONLY, 0.5, 5.0, event=epos.event, volume_cache=cache,
        volume_key=key,
    )  # fmt: skip


def test_concentration_field_counts_once_per_target_and_assigns_species_only_when_needed(monkeypatch, tmp_path):
    _app()
    from lime_apt.app import interface_view as iv
    from lime_apt.app._result_cache import LastResult
    from lime_apt.io.rrng import read_rrng

    path = tmp_path / "r.rrng"
    path.write_text(RRNG)
    ranges = read_rrng(path)
    calls = _counting(monkeypatch, iv, "concentration_counts")
    assigned = []
    assign = iv.assign_species
    monkeypatch.setattr(iv, "assign_species", lambda *a, **k: assigned.append(1) or assign(*a, **k))
    epos, cache = _Epos(), LastResult()
    first = _run(_concentration_worker(epos, ranges, cache, ("conc", 0), 0))
    _run(_concentration_worker(epos, ranges, cache, ("conc", 0), 0, threshold=0.3))
    assert len(calls) == 1 and len(assigned) == 1  # the PME proxigram needs no species either
    _run(_concentration_worker(epos, ranges, cache, ("conc", 1), 1))
    assert len(calls) == 2
    uncached = _run(_concentration_worker(epos, ranges, None, None, 0))
    assert _equal(first.field, uncached.field)


def test_interface_key_of_a_concentration_field_holds_the_species_assignment_and_target():
    _app()
    from test_app import _close_widget

    from lime_apt.app import interface_view as iv

    class _Ranged(_Dataset):
        def __init__(self, ranges):
            self.ranges = self.effective_ranges = ranges

    view = iv.InterfaceView()
    try:
        view._dataset = _Ranged(None)
        pme_key = view._volume_key(None)
        view._field_combo.blockSignals(True)
        view._field_combo.setCurrentIndex(view._field_combo.findData(iv._FIELD_CONCENTRATION))
        view._field_combo.blockSignals(False)
        assert view._volume_key(None) != pme_key
        assert len(view._volume_key(None)) == len(pme_key) + 2  # species assignment and target
    finally:
        _close_widget(view)
