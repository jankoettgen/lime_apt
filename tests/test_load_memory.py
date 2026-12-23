"""Load-time analyses in blocks (issue #51): same numbers as before, bounded memory.

The references below are the all-at-once constructions the blocked code replaced (`np.unique`
over all ions); the blocked versions have to reproduce them bit for bit, whatever the block size,
and the memory tests bound the peak of NumPy allocations (`tracemalloc`) as in
`test_control_memory.py`.
"""

import itertools
import tracemalloc

import numpy as np
import pytest
from synthetic import make_epos_file

from lime_apt.analysis import detector as detector_module
from lime_apt.analysis import event_ratio as event_ratio_module
from lime_apt.analysis import interface as interface_module
from lime_apt.analysis import multiplicity as multiplicity_module
from lime_apt.analysis.correlation import correlation_histogram, epos_correlation_fields
from lime_apt.analysis.detector import dead_time_histogram
from lime_apt.analysis.event_ratio import (
    BinnedRatio,
    histogram_bin_index,
    ratio_over_events,
)
from lime_apt.analysis.interface import (
    concentration_proxigram,
    fit_plane,
    signed_distance_to_plane,
)
from lime_apt.analysis.multiplicity import (
    multiplicity_profile_by_field,
    multiplicity_proxigram,
    multiplicity_statistics,
    multiplicity_volume,
)
from lime_apt.analysis.spectrum import pulse_statistics
from lime_apt.core import events as events_module
from lime_apt.core import histogram as histogram_module
from lime_apt.core.events import (
    event_blocks,
    events_in_order,
    first_ions,
    first_ions_and_counts,
)
from lime_apt.core.histogram import histogramdd_in_blocks
from lime_apt.core.pairs import event_pairs
from lime_apt.io import rrng as rrng_module
from lime_apt.io.epos import EposData, read_epos
from lime_apt.io.rrng import assign_species


def _dataset(n_events, seed):
    rng = np.random.default_rng(seed)
    mult = rng.choice([1, 2, 3, 4, 6, 9], size=n_events, p=[0.35, 0.3, 0.2, 0.1, 0.04, 0.01])
    event = np.repeat(np.arange(n_events), mult)
    return np.repeat(mult, mult).astype(">u4"), event, rng


def _reference_ratio_over_events(event, numerator, denominator=None, bin_index=None, n_bins=1):
    """`ratio_over_events` as it was before issue #51: every ion at once."""
    event = np.asarray(event)
    z = np.asarray(numerator, dtype=np.float64)
    n = np.ones(event.size) if denominator is None else np.asarray(denominator, dtype=np.float64)
    b = np.zeros(event.size, dtype=np.int64) if bin_index is None else np.asarray(bin_index, np.int64)
    keep = (b >= 0) & (b < n_bins) & ((z != 0) | (n != 0))
    event, z, n, b = event[keep].astype(np.int64), z[keep], n[keep], b[keep]
    if event.size:
        span = int(event.max()) - int(event.min()) + 1
        key = b * span + (event - int(event.min()))
        groups, inverse = np.unique(key, return_inverse=True)
        z_group = np.bincount(inverse, weights=z)
        n_group = np.bincount(inverse, weights=n)
        bin_group = groups // span
    else:
        z_group = n_group = np.zeros(0)
        bin_group = np.zeros(0, dtype=np.int64)
    z_sum = np.bincount(bin_group, weights=z_group, minlength=n_bins)
    n_sum = np.bincount(bin_group, weights=n_group, minlength=n_bins)
    n_events = np.bincount(bin_group, minlength=n_bins)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(n_sum > 0, z_sum / n_sum, np.nan)
        residual = z_group - ratio[bin_group] * n_group
        sum_sq = np.bincount(bin_group, weights=residual**2, minlength=n_bins)
        variance = n_events / (n_events - 1.0) * sum_sq / n_sum**2
    ratio_err = np.where((n_events >= 2) & (n_sum > 0), np.sqrt(variance), np.nan)
    numerator_err = np.sqrt(np.bincount(bin_group, weights=z_group**2, minlength=n_bins))
    return BinnedRatio(ratio, ratio_err, z_sum, numerator_err, n_sum, n_events)


def _small_blocks(monkeypatch, size):
    for module in (events_module, event_ratio_module, multiplicity_module, interface_module):
        monkeypatch.setattr(module, "EVENT_BLOCK", size)


def _assert_identical(got, expected):
    for name in ("ratio", "ratio_err", "numerator", "numerator_err", "denominator", "n_events"):
        a, b = getattr(got, name), getattr(expected, name)
        assert a.dtype == b.dtype, name
        np.testing.assert_array_equal(a, b, err_msg=name)
        assert a.tobytes() == b.tobytes(), name  # bit for bit, signed zeros and NaNs included


@pytest.mark.parametrize("block_size", [1, 7, 1000, 10**9])
def test_ratio_over_events_in_blocks_is_bit_identical_to_the_all_at_once_construction(monkeypatch, block_size):
    mult, event, rng = _dataset(3000, seed=1)
    n = event.size
    z = rng.random(n) < 0.3
    weights = rng.normal(1.0, 0.5, n)
    bins = rng.integers(-2, 12, n)  # some outside 0..9
    cases = [
        {"numerator": mult > 1},
        {"numerator": weights, "denominator": rng.random(n) * 3},
        {"numerator": z, "bin_index": bins, "n_bins": 10},
        {"numerator": weights * z, "denominator": np.where(z, 0.0, 1.0), "bin_index": bins, "n_bins": 10},
        {"numerator": np.zeros(n), "denominator": np.zeros(n)},  # nothing kept
    ]
    expected = [_reference_ratio_over_events(event, **kw) for kw in cases]
    _small_blocks(monkeypatch, block_size)
    for kw, ref in zip(cases, expected, strict=True):
        _assert_identical(ratio_over_events(event, **kw), ref)


def test_ratio_over_events_with_events_out_of_order_is_the_all_at_once_construction(monkeypatch):
    _, event, rng = _dataset(500, seed=2)
    shuffled = rng.permutation(event)
    z = rng.random(shuffled.size) < 0.4
    bins = rng.integers(0, 4, shuffled.size)
    ref = _reference_ratio_over_events(shuffled, z, bin_index=bins, n_bins=4)
    _small_blocks(monkeypatch, 5)
    assert not events_in_order(shuffled)
    _assert_identical(ratio_over_events(shuffled, z, bin_index=bins, n_bins=4), ref)


def test_ratio_over_events_of_no_ions_is_unchanged():
    empty = np.zeros(0, dtype=np.int64)
    _assert_identical(ratio_over_events(empty, empty, n_bins=3), _reference_ratio_over_events(empty, empty, n_bins=3))


@pytest.mark.parametrize("block_size", [1, 3, 64, 10**9])
def test_event_blocks_cover_every_ion_once_and_never_split_an_event(block_size):
    _, event, _ = _dataset(200, seed=3)
    blocks = list(event_blocks(event, block_size))
    assert blocks[0][0] == 0 and blocks[-1][1] == event.size
    assert all(a[1] == b[0] for a, b in itertools.pairwise(blocks))
    for start, stop in blocks[:-1]:
        assert event[stop - 1] != event[stop]
    # a block runs on to the end of the event its last ion belongs to: at most 8 more (mult <= 9)
    assert all(stop - start <= block_size + 8 for start, stop in blocks)


@pytest.mark.parametrize("block_size", [1, 5, 10**9])
def test_first_ions_and_counts_are_those_of_np_unique(block_size):
    _, event, rng = _dataset(700, seed=4)
    for values in (event, event[:1], event[:0], rng.permutation(event)):
        _, first, counts = np.unique(values, return_index=True, return_counts=True)
        got_first, got_counts = first_ions_and_counts(values, block_size)
        assert got_first.dtype == first.dtype and got_counts.dtype == counts.dtype
        np.testing.assert_array_equal(got_first, first)
        np.testing.assert_array_equal(got_counts, counts)
        only_first = first_ions(values, block_size)
        assert only_first.dtype == first.dtype
        np.testing.assert_array_equal(only_first, first)


def _reference_multiplicity_statistics(mult, event):
    """The parts of `multiplicity_statistics` that used `np.unique` and `ratio_over_events`."""
    multiplicities, ion_counts = np.unique(mult, return_counts=True)
    _, first_of_event, ions_per_event = np.unique(event, return_index=True, return_counts=True)
    pme_err = float(_reference_ratio_over_events(event, mult > 1).ratio_err[0])
    return multiplicities, ion_counts, mult[first_of_event], ions_per_event, pme_err


@pytest.mark.parametrize("block_size", [1, 11, 10**9])
def test_multiplicity_statistics_in_blocks_is_bit_identical(monkeypatch, block_size):
    mult, event, _ = _dataset(2000, seed=5)
    multiplicities, ion_counts, event_mult, ions_per_event, pme_err = _reference_multiplicity_statistics(mult, event)
    _small_blocks(monkeypatch, block_size)
    result = multiplicity_statistics(mult, event)
    assert result.multiplicities.dtype == multiplicities.dtype == np.dtype(">u4")
    np.testing.assert_array_equal(result.multiplicities, multiplicities)
    assert result.ion_counts.dtype == ion_counts.dtype
    np.testing.assert_array_equal(result.ion_counts, ion_counts)
    _, event_counts = np.unique(event_mult, return_counts=True)
    np.testing.assert_array_equal(result.event_counts, event_counts)
    expected_err = np.sqrt(
        np.bincount(np.searchsorted(multiplicities, event_mult), weights=ions_per_event.astype(float) ** 2)
    )
    assert result.ion_counts_err.tobytes() == expected_err.tobytes()
    assert np.float64(result.pme_err).tobytes() == np.float64(pme_err).tobytes()


def _detector_data(n_events, seed):
    mult, event, rng = _dataset(n_events, seed)
    n = event.size
    det_x = rng.uniform(-40, 40, n).astype(np.float32)
    det_y = rng.uniform(-40, 40, n).astype(np.float32)
    tof = rng.uniform(100, 5000, n).astype(np.float32)
    xyz = [rng.uniform(lo, hi, n).astype(np.float32) for lo, hi in ((-30, 30), (-30, 30), (0, 120))]
    return mult, event, det_x, det_y, tof, xyz


@pytest.mark.parametrize("block_size", [1, 17, 10**9])
def test_histogramdd_in_blocks_is_bit_identical_to_one_call(block_size):
    rng = np.random.default_rng(7)
    a = rng.normal(0, 1, 5000).astype(np.float32)
    b = rng.uniform(-3, 3, 5000).astype(np.float32)
    b[::50] = 3.0  # on the last explicit edge
    for bins in ([30, 20], [40, np.linspace(-3, 3, 13)], [np.linspace(-4, 4, 9), np.linspace(-3, 3, 7)]):
        for sample in ((a, b), (a[:0], b[:0]), (a[:1], b[:1])):

            def blocks(sample=sample):
                for k in range(0, sample[0].size, block_size):
                    yield sample[0][k : k + block_size], sample[1][k : k + block_size]

            expected, expected_edges = np.histogramdd(sample, bins=bins)
            counts, edges = histogramdd_in_blocks(blocks, bins)
            assert counts.tobytes() == expected.tobytes() and counts.dtype == expected.dtype
            for e, x in zip(edges, expected_edges, strict=True):
                assert e.dtype == x.dtype and e.tobytes() == x.tobytes()


def _reference_dead_time_histogram(det_x, det_y, tof, i, j, distance_bins, tof_bins, mult=None, multiplicity_range=None):
    """`dead_time_histogram` as it was before issue #51: every pair at once."""
    if multiplicity_range is not None:
        low, high = multiplicity_range
        selected = (mult[i] >= low) & (mult[i] <= high)
        i, j = i[selected], j[selected]
    distance = np.hypot(det_x[i] - det_x[j], det_y[i] - det_y[j])
    return np.histogram2d(distance, tof[j] - tof[i], bins=[distance_bins, tof_bins])


@pytest.mark.parametrize("block_size", [1, 13, 1000, 10**9])
def test_dead_time_histogram_in_blocks_is_bit_identical(monkeypatch, block_size):
    mult, event, det_x, det_y, tof, _ = _detector_data(1500, seed=8)
    i, j = event_pairs(mult, event)
    cases = [
        {"distance_bins": 50, "tof_bins": 40},
        {"distance_bins": 50, "tof_bins": np.linspace(0.0, 300.0, 41)},
        {"distance_bins": 30, "tof_bins": 30, "mult": mult, "multiplicity_range": (3, 4)},
        {"distance_bins": 30, "tof_bins": 30, "mult": mult, "multiplicity_range": (20, 30)},  # no pair
    ]
    expected = [_reference_dead_time_histogram(det_x, det_y, tof, i, j, **kw) for kw in cases]
    monkeypatch.setattr(detector_module, "CONTROL_BLOCK", block_size)
    for kw, (counts, d_edges, t_edges) in zip(cases, expected, strict=True):
        result = dead_time_histogram(det_x, det_y, tof, i, j, **kw)
        assert result.counts.tobytes() == counts.tobytes()
        assert result.distance_edges.tobytes() == d_edges.tobytes()
        assert result.tof_edges.tobytes() == t_edges.tobytes()


def test_dead_time_histogram_peak_memory_is_a_block_not_the_pairs(monkeypatch):
    """Before: `np.histogram2d` over all pairs (the distances, ToF differences, their stacked
    float sample and int64 bin indices: ~42 bytes per pair, measured; 3.9 GiB on 65 million ions)."""
    mult, event, det_x, det_y, tof, _ = _detector_data(200_000, seed=10)
    i, j = event_pairs(mult, event)
    block = 1 << 14
    monkeypatch.setattr(detector_module, "CONTROL_BLOCK", block)
    peak = _peak_bytes(lambda: dead_time_histogram(det_x, det_y, tof, i, j, 200, 200))
    limit = 200 * block + 2_000_000  # ~5 MB; before: 20.7 MB here
    assert peak < limit, (peak, limit, i.size)


@pytest.mark.parametrize("block_size", [1, 19, 10**9])
def test_multiplicity_volume_in_blocks_is_bit_identical(monkeypatch, block_size):
    mult, _, _, _, _, (x, y, z) = _detector_data(1500, seed=9)
    edges = [multiplicity_module._cube_edges(v, 4.0) for v in (x, y, z)]
    expected_count, _ = np.histogramdd((x, y, z), bins=edges)
    multi = mult > 1
    expected_multi, _ = np.histogramdd((x[multi], y[multi], z[multi]), bins=edges)
    _small_blocks(monkeypatch, block_size)
    volume = multiplicity_volume(x, y, z, mult, 4.0, min_counts=2)
    assert volume.count_volume.tobytes() == expected_count.tobytes()
    with np.errstate(divide="ignore", invalid="ignore"):
        expected_pme = np.where(expected_count >= 2, expected_multi / expected_count, np.nan)
    assert volume.pme_volume.tobytes() == expected_pme.tobytes()


@pytest.mark.parametrize("n_threads", [1, 4])
def test_multiplicity_volume_peak_memory_is_a_block_not_the_ions(monkeypatch, n_threads):
    """Before: `np.histogramdd` over all ions and once more over copies of the multi-hit ions
    (35.3 MB here, ~50 bytes per ion; 3.1 GiB on 65 million ions). On threads (issue #68): per
    thread a block and its two count volumes, up to two blocks per thread handed out ahead."""
    mult, _, _, _, _, (x, y, z) = _detector_data(300_000, seed=11)
    block = 1 << 14
    _small_blocks(monkeypatch, block)
    monkeypatch.setattr(histogram_module, "VOLUME_BLOCK", block)
    monkeypatch.setattr(histogram_module, "thread_count", lambda *args, **kwargs: n_threads)
    peak = _peak_bytes(lambda: multiplicity_volume(x, y, z, mult, 2.0))
    voxels = np.prod([multiplicity_module._cube_edges(v, 2.0).size - 1 for v in (x, y, z)])
    limit = 4 * 8 * int(voxels) + 200 * block + 2_000_000  # the volumes, plus a block
    if n_threads > 1:
        limit += 2 * n_threads * (2 * 8 * int(voxels) + 200 * block)
    assert peak < limit, (peak, limit, x.size)


def _reference_proxigram(x, y, z, weights_mask, ranged, event, plane, bins):
    """Both proxigrams as they were before issue #51: distances of all ions at once. Returns
    (n_ions, n_selected, edges, fraction_err) over the ions in `ranged`."""
    distance = signed_distance_to_plane(x, y, z, plane)[ranged]
    if bins is None:
        lo = distance.min()
        n_bins = max(int(np.ceil((distance.max() - lo) / 0.5)), 1)
        bins = lo + np.arange(n_bins + 1) * 0.5
    n_ions, edges = np.histogram(distance, bins=bins)
    selected = weights_mask[ranged]
    n_selected, _ = np.histogram(distance[selected], bins=edges)
    err = _reference_ratio_over_events(
        event[ranged], selected, bin_index=histogram_bin_index(distance, edges), n_bins=edges.size - 1
    ).ratio_err
    return n_ions, n_selected, edges, err


@pytest.mark.parametrize("block_size", [1, 2, 9, 1000, 10**9])
def test_proxigrams_in_blocks_are_bit_identical(monkeypatch, block_size):
    mult, event, _, _, _, (x, y, z) = _detector_data(1500, seed=12)
    rng = np.random.default_rng(13)
    species = rng.integers(-2, 4, event.size)
    plane = fit_plane(np.column_stack([rng.normal(0, 20, 50), rng.normal(0, 20, 50), rng.normal(60, 3, 50)]))
    everything = np.ones(event.size, dtype=bool)
    shuffled = rng.permutation(event)
    cases = []
    for bins in (None, 37, np.linspace(-80, 80, 41)):
        cases.append(("mult", bins, event))
        cases.append(("conc", bins, event))
    cases.append(("mult", None, shuffled))
    expected = []
    for kind, bins, ev in cases:
        if kind == "mult":
            expected.append(_reference_proxigram(x, y, z, mult > 1, everything, ev, plane, bins))
        else:
            expected.append(_reference_proxigram(x, y, z, np.isin(species, [1, 3]), species >= 0, ev, plane, bins))
    _small_blocks(monkeypatch, block_size)
    for (kind, bins, ev), (n_ions, n_selected, edges, err) in zip(cases, expected, strict=True):
        if kind == "mult":
            result = multiplicity_proxigram(x, y, z, mult, plane, bins=bins, event=ev)
        else:
            result = concentration_proxigram(x, y, z, species, [1, 3], plane, bins=bins, event=ev)
        assert result.n_ions.tobytes() == n_ions.tobytes() and result.n_ions.dtype == n_ions.dtype
        assert result.edges.tobytes() == edges.tobytes() and result.edges.dtype == edges.dtype
        with np.errstate(divide="ignore", invalid="ignore"):
            assert result.fraction.tobytes() == (n_selected / n_ions).tobytes()
        assert result.fraction_err.tobytes() == err.tobytes(), (kind, bins)


@pytest.mark.parametrize("keep_groups, n_threads", [(False, 1), (False, 4), (True, 1), (True, 4)])
def test_multiplicity_proxigram_peak_memory_is_a_block_not_the_ions(monkeypatch, keep_groups, n_threads):
    """Before: the stacked coordinates (24 bytes per ion), their float64 offsets from the plane
    (24), the distances (8), their bin index (8) and the copies of the error computation: well
    over 60 bytes per ion, 2.7 GiB on 65 million ions after the fix of the errors alone. In one
    pass (issue #68) the (bin, event) groups of every block are kept for the error's second
    pass, at most 24 bytes per ion -- only when the free memory allows; without, two passes and
    a block's memory per thread, as before."""
    mult, event, _, _, _, (x, y, z) = _detector_data(300_000, seed=14)
    rng = np.random.default_rng(15)
    plane = fit_plane(np.column_stack([rng.normal(0, 20, 50), rng.normal(0, 20, 50), rng.normal(60, 3, 50)]))
    block = 1 << 14
    _small_blocks(monkeypatch, block)
    monkeypatch.setattr(interface_module, "free_memory_bytes", lambda: (1 << 50) if keep_groups else (1 << 30))
    monkeypatch.setattr(interface_module, "thread_count", lambda *args, **kwargs: n_threads)
    edges = np.linspace(-100, 100, 401)
    peak = _peak_bytes(lambda: multiplicity_proxigram(x, y, z, mult, plane, bins=edges, event=event))
    limit = 300 * block * (1 if n_threads == 1 else 2 * n_threads) + 2_000_000  # ~7 MB; before: 77.9 MB here
    if keep_groups:
        limit += interface_module.PROXIGRAM_GROUP_BYTES * x.size
    assert peak < limit, (peak, limit, x.size)


def test_correlation_histogram_and_profile_of_the_raw_fields_equal_those_of_float64_copies(tmp_path):
    """The Correlations view used to copy both fields to float64 first; without the
    copies the results are the same for every field, in the dtypes `read_epos` gives them
    (big-endian float32, uint32, the derived fields)."""
    rng = np.random.default_rng(16)
    path = tmp_path / "fields.epos"
    make_epos_file(path, rng.choice([1, 2, 3, 5], size=3000, p=[0.5, 0.3, 0.15, 0.05]), seed=16)
    data = read_epos(path)
    fields = epos_correlation_fields(data)
    names = list(fields)
    for a_name, b_name in zip(names, names[1:] + names[:1], strict=True):
        a, b = fields[a_name], fields[b_name]
        a64, b64 = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        ranges = [(float(np.min(v)), float(np.max(v)) + 1.0) for v in (a64, b64)]
        raw = correlation_histogram(a, b, 37, ranges[0], 23, ranges[1])
        copied = correlation_histogram(a64, b64, 37, ranges[0], 23, ranges[1])
        assert raw.counts.tobytes() == copied.counts.tobytes(), (a_name, b_name)
        raw_profile = multiplicity_profile_by_field(a, data.mult, n_bins=41, event=data.event)
        copied_profile = multiplicity_profile_by_field(a64, data.mult, n_bins=41, event=data.event)
        for name in ("edges", "fraction", "n_ions", "fraction_err"):
            assert getattr(raw_profile, name).tobytes() == getattr(copied_profile, name).tobytes(), (a_name, name)


def test_correlation_fields_are_computed_when_looked_up():
    """`epos_correlation_fields` makes nothing up front: the forward-filled pslep and the radius
    are computed only for the quantity asked for."""
    _, event, rng = _dataset(50_000, seed=17)
    n = event.size
    f32 = lambda: rng.uniform(-40, 40, n).astype(np.float32)
    first = np.r_[True, event[1:] != event[:-1]]
    ipp = np.where(first, np.bincount(event)[event], 0).astype(np.uint32)
    data = EposData(x=f32(), y=f32(), z=f32(), m_n=f32(), tof=f32(), v_dc=f32(), v_pulse=f32(),
                    det_x=f32(), det_y=f32(), pslep=np.where(first, 3, 0).astype(np.uint32), ipp=ipp,
                    mult=np.bincount(event)[event], event=event)
    peak = _peak_bytes(lambda: epos_correlation_fields(data)["mass"])
    assert peak < 100_000, peak  # before: the forward fill and the radius, ~8 bytes per ion


def test_pulse_statistics_are_those_of_np_unique(monkeypatch):
    _, event, rng = _dataset(3000, seed=18)
    pslep = np.where(np.r_[True, event[1:] != event[:-1]], rng.integers(1, 500, event.size), 0).astype(">u4")
    _, first = np.unique(event, return_index=True)
    _small_blocks(monkeypatch, 7)
    result = pulse_statistics(pslep, np.bincount(event)[event], event)
    assert result.pulse_gaps.dtype == pslep[first].dtype
    assert result.pulse_gaps.tobytes() == pslep[first].tobytes()
    assert result.n_events == first.size and result.total_pulses == int(pslep[first].sum())


def test_pulse_statistics_peak_memory_is_its_result_plus_a_block(monkeypatch):
    """Before: `np.unique(event, return_index=True)` sorted int64 copies of every ion (2.0 GiB
    traced on 65 million ions). Now: the first-ion indices (8 bytes per event), the pulse gaps
    (4) and block-sized transients."""
    _, event, _ = _dataset(400_000, seed=19)
    pslep = np.where(np.r_[True, event[1:] != event[:-1]], 7, 0).astype(">u4")
    mult = np.bincount(event)[event]
    block = 1 << 14
    _small_blocks(monkeypatch, block)
    peak = _peak_bytes(lambda: pulse_statistics(pslep, mult, event))
    n_events = int(event[-1]) + 1
    limit = 12 * n_events + 100 * block + 2_000_000  # ~8 MB here
    assert peak < limit, (peak, limit)


def _ranges(path, rows):
    """Ranges read from a range file with `rows` of (lower, upper, species name)."""
    from lime_apt.io.rrng import read_rrng

    names = sorted({name for _, _, name in rows})
    lines = ["[Ions]", f"Number={len(names)}", *(f"Ion{k + 1}={n}" for k, n in enumerate(names)),
             "[Ranges]", f"Number={len(rows)}"]
    lines += [f"Range{k + 1}={lo:.4f} {hi:.4f} Vol:0.01 {n}:1 Color:FF0000" for k, (lo, hi, n) in enumerate(rows)]
    path.write_text("\n".join(lines) + "\n")
    return read_rrng(path)


def _reference_assign_species(m_n, ranges):
    """`assign_species` as it was before issue #51: every ion at once (`on_overlap="mark"`). The
    upper end of a range is not part of it (issue #36), here as there."""
    if ranges.overlaps:
        return rrng_module._assign_species_with_overlaps(m_n, ranges)
    idx = np.searchsorted(ranges.range_lower, m_n, side="right") - 1
    idx_clipped = np.clip(idx, 0, ranges.range_lower.size - 1)
    in_range = (idx >= 0) & (m_n < ranges.range_upper[idx_clipped])
    result = np.full(m_n.shape, -1, dtype=ranges.range_species.dtype)
    result[in_range] = ranges.range_species[idx_clipped[in_range]]
    return result


@pytest.mark.parametrize("block_size", [1, 7, 1000, 10**9])
def test_assign_species_in_blocks_is_bit_identical(tmp_path, monkeypatch, block_size):
    rng = np.random.default_rng(20)
    m_n = rng.uniform(0, 100, 5000).astype(np.float32)
    m_n[:5] = [10.0, 20.0, 20.0, 35.0, 60.0]  # on bounds
    touching = _ranges(tmp_path / "t.rrng", [(10, 20, "A"), (20, 30, "B"), (50, 60, "A")])
    overlapping = _ranges(tmp_path / "o.rrng", [(10, 20, "A"), (15, 30, "B"), (50, 60, "A"), (55, 58, "A")])
    expected = [_reference_assign_species(m_n, r) for r in (touching, overlapping)]
    assert overlapping.overlaps and not touching.overlaps
    monkeypatch.setattr(rrng_module, "_ASSIGN_BLOCK", block_size)
    for ranges, ref in zip((touching, overlapping), expected, strict=True):
        got = assign_species(m_n, ranges, on_overlap="mark")
        assert got.dtype == ref.dtype and got.tobytes() == ref.tobytes()


@pytest.mark.parametrize("n_threads", [1, 4])
def test_assign_species_peak_memory_is_its_result_plus_a_block(tmp_path, monkeypatch, n_threads):
    """Before: the int64 range indices, their clipped copy and the masks over every ion beside the
    result (4.5 GiB traced on 122 million ions). On threads (follow-up of issue #68) a block per
    thread."""
    rng = np.random.default_rng(21)
    m_n = rng.uniform(0, 100, 1_000_000).astype(np.float32)
    ranges = _ranges(tmp_path / "t.rrng", [(10, 20, "A"), (20, 30, "B"), (50, 60, "A")])
    block = 1 << 14
    monkeypatch.setattr(rrng_module, "_ASSIGN_BLOCK", block)
    peak = _peak_bytes(lambda: assign_species(m_n, ranges, on_overlap="mark", n_threads=n_threads))
    limit = ranges.range_species.itemsize * m_n.size + 50 * block * n_threads + 1_000_000  # ~10 MB here
    assert peak < limit, (peak, limit)


def _reference_composition(species_index, n_atoms, species_composition, event):
    """The four composition results as computed before issue #51: assigned ions selected at once.
    Returns {name: {field: value}}."""
    assigned = species_index >= 0
    n_assigned = int(np.sum(assigned))
    n_unranged = int(np.sum(species_index == -1))
    n_ambiguous = int(np.sum(species_index == -2))
    assigned_n_atoms = n_atoms[species_index[assigned]]
    over = _reference_ratio_over_events(event[assigned], assigned_n_atoms > 1)
    n_molecular = int(np.sum(assigned_n_atoms > 1))
    pmi = {"fraction": n_molecular / n_assigned if n_assigned else float("nan"),
           "fraction_err": float(over.ratio_err[0]) if n_assigned else float("nan"),
           "n_molecular": n_molecular, "n_molecular_err": float(over.numerator_err[0]),
           "n_assigned": n_assigned, "n_unranged": n_unranged, "n_ambiguous": n_ambiguous}
    values, counts = np.unique(assigned_n_atoms, return_counts=True)
    fragment = {"mean": float(np.sum(assigned_n_atoms) / n_assigned) if n_assigned else float("nan"),
                "mean_err": float(_reference_ratio_over_events(event[assigned], assigned_n_atoms).ratio_err[0]),
                "n_assigned": n_assigned, "distribution": {int(v): int(c) for v, c in zip(values, counts, strict=True)},
                "n_unranged": n_unranged, "n_ambiguous": n_ambiguous}
    n_species = len(species_composition)
    ion_counts = np.bincount(species_index[assigned], minlength=n_species).astype(np.int64)[:n_species]
    distribution = {"ion_counts": ion_counts, "n_assigned": n_assigned, "n_unranged": n_unranged,
                    "n_ambiguous": n_ambiguous}
    elements = sorted({e for comp in species_composition for e, _ in comp})
    element_atoms = np.zeros((n_species, len(elements)))
    for s, comp in enumerate(species_composition):
        for e, c in comp:
            element_atoms[s, elements.index(e)] += c
    sp = species_index[assigned]
    ion_atoms = element_atoms.sum(axis=1)[sp]
    errs = np.array([_reference_ratio_over_events(event[assigned], element_atoms[sp, k], ion_atoms).ratio_err[0]
                     for k in range(len(elements))])
    atoms = {"atom_fraction_err": errs, "n_assigned": n_assigned}
    return {"pmi": pmi, "fragment": fragment, "distribution": distribution, "atoms": atoms}


def _same(a, b):
    if isinstance(a, np.ndarray):
        return a.dtype == np.asarray(b).dtype and a.tobytes() == np.asarray(b).tobytes()
    if isinstance(a, float):
        return np.float64(a).tobytes() == np.float64(b).tobytes()
    if isinstance(a, dict):
        return list(a.items()) == list(b.items())  # order included
    return type(a) is type(b) and a == b


@pytest.mark.parametrize("block_size", [1, 7, 1000, 10**9])
def test_composition_in_blocks_is_bit_identical(monkeypatch, block_size):
    from lime_apt.analysis import composition as composition_module
    from lime_apt.analysis.composition import (
        atomic_composition,
        mean_fragment_size,
        molecular_ion_fraction,
        species_distribution,
    )

    _, event, rng = _dataset(2000, seed=22)
    n_atoms = np.array([1, 2, 1, 3], dtype=np.int64)
    species_composition = [(("Al", 1),), (("Al", 1), ("O", 1)), (("Ni", 1),), (("Ni", 2), ("O", 1))]
    cases = [
        ("in order", rng.integers(-2, 4, event.size), event),
        ("events out of order", rng.integers(-2, 4, event.size), rng.permutation(event)),
        ("nothing assigned", np.full(event.size, -1), event),
    ]
    expected = [_reference_composition(s, n_atoms, species_composition, e) for _, s, e in cases]
    for module in (events_module, composition_module):
        monkeypatch.setattr(module, "EVENT_BLOCK", block_size)
    for (name, species, ev), ref in zip(cases, expected, strict=True):
        got = {
            "pmi": molecular_ion_fraction(species, n_atoms, event=ev),
            "fragment": mean_fragment_size(species, n_atoms, event=ev),
            "distribution": species_distribution(species, len(species_composition)),
            "atoms": atomic_composition(species, species_composition, event=ev),
        }
        for result, fields in ref.items():
            for field, value in fields.items():
                assert _same(getattr(got[result], field), value), (name, result, field)


def _ratio_threads(monkeypatch, keep_groups, n_threads):
    """The errors over events on `n_threads` threads, with the (bin, event) groups kept for the
    second pass (free memory without end) or not (none free) (issue #91)."""
    from lime_apt.analysis import event_ratio as event_ratio_module

    monkeypatch.setattr(event_ratio_module, "free_memory_bytes", lambda: (1 << 50) if keep_groups else 0)
    monkeypatch.setattr(event_ratio_module, "thread_count", lambda *args, **kwargs: n_threads)


# kept (bin, event) groups: two float64 sums and an int64 bin each, at most one group per ion
_GROUP_BYTES = 24


@pytest.mark.parametrize("keep_groups, n_threads", [(False, 1), (False, 4), (True, 1), (True, 4)])
def test_composition_peak_memory_is_a_block_not_the_assigned_ions(monkeypatch, keep_groups, n_threads):
    """Before: the assigned ions' species, events, atoms per ion and one numerator per element, in
    int64/float64 over all of them (4.4 GiB traced on 122 million ions). On threads (issue #91) a
    block per thread, and the groups of the first pass when kept: at most 24 bytes per ion and
    ratio (here three elements in one pass)."""
    from lime_apt.analysis import composition as composition_module
    from lime_apt.analysis.composition import (
        atomic_composition,
        mean_fragment_size,
        molecular_ion_fraction,
    )

    _, event, rng = _dataset(300_000, seed=23)
    species = rng.integers(-1, 4, event.size)
    n_atoms = np.array([1, 2, 1, 3], dtype=np.int64)
    species_composition = [(("Al", 1),), (("Al", 1), ("O", 1)), (("Ni", 1),), (("Ni", 2), ("O", 1))]
    block = 1 << 14
    for module in (events_module, composition_module):
        monkeypatch.setattr(module, "EVENT_BLOCK", block)
    _ratio_threads(monkeypatch, keep_groups, n_threads)

    def run():
        molecular_ion_fraction(species, n_atoms, event=event)
        mean_fragment_size(species, n_atoms, event=event)
        atomic_composition(species, species_composition, event=event)

    peak = _peak_bytes(run)
    limit = 300 * block * (1 if n_threads == 1 else 2 * n_threads) + 2_000_000  # ~7 MB here
    if keep_groups:
        limit += 3 * _GROUP_BYTES * event.size
    assert peak < limit, (peak, limit, event.size)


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


@pytest.mark.parametrize("keep_groups, n_threads", [(False, 1), (False, 4), (True, 1), (True, 4)])
def test_multiplicity_statistics_peak_memory_is_per_event_plus_a_block(monkeypatch, keep_groups, n_threads):
    """Before: the PME error alone made float64 and int64 copies of every ion, its keys and the
    sort of `np.unique` (~80 bytes per ion), and the event grouping sorted `event` once more
    (7.8 GiB process peak on 65 million ions). Now: per-event arrays (first ion, ions per event,
    their float copy, the event multiplicities: ~30 bytes per event) and block-sized transients."""
    mult, event, _ = _dataset(400_000, seed=6)
    block = 1 << 14
    _small_blocks(monkeypatch, block)
    _ratio_threads(monkeypatch, keep_groups, n_threads)
    peak = _peak_bytes(lambda: multiplicity_statistics(mult, event))
    n_events = int(event[-1]) + 1
    limit = 40 * n_events + 300 * block * (1 if n_threads == 1 else 2 * n_threads) + 2_000_000  # ~23 MB here; before: ~95 MB (~1 M ions)
    if keep_groups:  # the PME error's groups, one per event (on threads, issue #91)
        limit += _GROUP_BYTES * n_events
    assert peak < limit, (peak, limit, event.size)
