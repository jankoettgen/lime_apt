"""Excess pairs on decay tracks (issue #26, part 3): synthetic decays are found and counted, no
decay gives no excess, the fast version equals the reference and does not depend on threads or
blocks."""

import threading

import numpy as np
import pytest
import synthetic_dissociation as sd

from lime_apt.analysis.decay_tracks import decay_channels
from lime_apt.analysis.dissociation import (
    BORDERLINE,
    NO_SIGNAL,
    TRACK_LIKE,
    _sum_and_error,
    assigned_channels,
    decay_channel_excess,
    pme_without_assigned_channels,
)
from lime_apt.core.pairs import Cancelled, event_pairs
from lime_apt.reference.dissociation import channel_excess

F = 4e-3


def _run(m_n, mult, event, ranges, multiplicities=(2,), **kwargs):
    channels = decay_channels(ranges).channels
    i, j = event_pairs(mult, event)
    return decay_channel_excess(m_n, event, mult, i, j, channels, ranges, F, multiplicities, **kwargs)


def _assert_identical(a, b):
    """Every number of two `DecayChannelExcess` results equal, bit for bit (NaN equal to NaN)."""
    assert len(a.results) == len(b.results)
    for ra, rb in zip(a.results, b.results, strict=True):
        assert (ra.n_real_pairs, ra.n_control_pairs, ra.scale, ra.n_groups) == (rb.n_real_pairs, rb.n_control_pairs, rb.scale, rb.n_groups)
        for ca, cb in zip(ra.channels, rb.channels, strict=True):
            assert (ca.track, ca.naive_band, ca.node, ca.parent_end, ca.rating) == (cb.track, cb.naive_band, cb.node, cb.parent_end, cb.rating)
            for name in ("alpha_edges", "acceptance", "net", "net_error"):
                np.testing.assert_array_equal(getattr(ca, name), getattr(cb, name))


def test_a_synthetic_channel_is_found_with_the_number_of_decays_on_its_track():
    """CoNb 2+ -> Co+ + Nb+ with N decays at alpha uniform in [0, 1]: the corrected track excess
    estimates N times the alpha range of the bins used, times the share within the band
    (+-1 FWHM of a Gaussian of that FWHM: 98.1 %, minus 0.04 % in the side bands)."""
    ranges = sd.ranges(F)
    pulls, values = [], []
    for seed in range(5):
        m_n, mult, event = sd.dataset(60_000, decays=1500, seed=seed, rel_fwhm=F)
        (row,) = _run(m_n, mult, event, ranges).of(2).channels
        assert row.channel.label == "CoNb 2+ -> Co+ + Nb+"
        used = np.isfinite(row.net)
        share = float(np.sum(np.diff(row.alpha_edges)[used]))
        expected = 1500 * share * (0.98150 - 0.00041)
        pulls.append((row.track.value - expected) / row.track.error)
        values.append(row.track.value)
        assert row.rating == TRACK_LIKE
        assert row.bins_used >= 8
    assert max(abs(p) for p in pulls) < 3, pulls
    assert abs(np.mean(pulls)) < 3 / np.sqrt(5), pulls


def test_without_decays_the_excess_is_noise():
    ranges = sd.ranges(F)
    z = []
    for seed in range(5):
        m_n, mult, event = sd.dataset(60_000, decays=0, seed=10 + seed, rel_fwhm=F)
        result = _run(m_n, mult, event, ranges, multiplicities=(2, 3))
        for m in result.results:
            (row,) = m.channels
            z += [row.track.z, row.naive_band.z, row.parent_end.z]
            assert row.rating in (NO_SIGNAL, BORDERLINE)
    z = np.array(z)
    assert np.all(np.abs(z) < 5), z
    assert abs(z.mean()) < 3 / np.sqrt(z.size) + 0.3, z
    assert 0.4 < z.std() < 1.6, z


def test_fast_version_equals_the_reference_and_ignores_threads_and_blocks():
    ranges = sd.ranges(F)
    m_n, mult, event = sd.dataset(15_000, decays=400, seed=3, rel_fwhm=F)
    channels = decay_channels(ranges).channels
    i, j = event_pairs(mult, event)
    n_events = int(event[-1]) + 1
    for m in (2, 3):
        reference = channel_excess(m_n, event, mult, i, j, channels, ranges, F, m)
        runs = [
            decay_channel_excess(m_n, event, mult, i, j, channels, ranges, F, (m,), n_threads=t, block_size=b, max_groups=n_events)
            for t, b in ((1, None), (4, 1000), (3, 777))
        ]
        for run in runs[1:]:
            _assert_identical(run, runs[0])
        (row,) = runs[0].of(m).channels
        (ref,) = reference
        for name in ("naive_band", "node", "parent_end", "track"):
            value = getattr(row, name)
            np.testing.assert_allclose([value.value, value.error], ref[name], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(row.net, ref["net"], rtol=1e-9, atol=1e-9)
        np.testing.assert_array_equal(row.acceptance, ref["acceptance"])


def test_groups_of_events_give_nearly_the_same_error():
    ranges = sd.ranges(F)
    m_n, mult, event = sd.dataset(40_000, decays=800, seed=5, rel_fwhm=F)
    exact = _run(m_n, mult, event, ranges, max_groups=10**9).of(2).channels[0]
    grouped = _run(m_n, mult, event, ranges, max_groups=4096).of(2).channels[0]
    assert grouped.track.value == pytest.approx(exact.track.value, rel=1e-12)
    assert grouped.track.error == pytest.approx(exact.track.error, rel=0.1)


def test_cancel_stops_between_blocks():
    ranges = sd.ranges(F)
    m_n, mult, event = sd.dataset(20_000, decays=0, seed=1, rel_fwhm=F)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        _run(m_n, mult, event, ranges, cancel=cancel, block_size=1000)


def test_pme_without_the_assigned_channels():
    """Issue #98: the track excess of the channels rated track-like in the doubles, summed over the
    doubles and over the triples, is taken out as decays, (M - 2 N2 - N3) / (T - N2 - N3); its error
    is over the same event groups as the channels' own errors; no channel leaves the PME as it is."""
    ranges = sd.ranges(F)
    m_n, mult, event = sd.dataset(30_000, decays=1500, seed=3, rel_fwhm=F)
    result = _run(m_n, mult, event, ranges, (2, 3))
    numbers = assigned_channels(result)
    assert numbers == (1,)  # CoNb 2+ -> Co+ + Nb+
    for res in result.results:
        for c in res.channels:
            assert c.track_groups.shape == (res.n_groups,)
            assert float(c.track_groups.sum()) == pytest.approx(c.track.value, abs=1e-6)
            again = _sum_and_error(np.arange(res.n_groups), c.track_groups, res.n_groups)
            assert again.error == pytest.approx(c.track.error, rel=1e-9)
    n2 = result.of(2).channels[0].track.value
    n3 = result.of(3).channels[0].track.value
    assert n2 > 1000
    T = mult.size
    M = int(np.count_nonzero(mult > 1))
    taken = pme_without_assigned_channels(mult, event, result, numbers)
    assert taken.pme == pytest.approx((M - 2 * n2 - n3) / (T - n2 - n3), abs=1e-12)
    assert taken.removed == pytest.approx({2: n2, 3: n3})
    assert taken.removed_err == pytest.approx({2: result.of(2).channels[0].track.error, 3: result.of(3).channels[0].track.error})
    assert taken.acceptance == 1.0
    # with the efficiency correction: the decayed events are moved down by one multiplicity before it
    import dataclasses

    from lime_apt.analysis.multiplicity import (
        correct_multiplicity_for_efficiency,
        multiplicity_statistics,
    )

    mine = pme_without_assigned_channels(mult, event, result, numbers, efficiency=0.8, efficiency_err=0.02)
    assert (mine.pme, mine.pme_err, mine.removed) == (taken.pme, taken.pme_err, taken.removed)
    stats = multiplicity_statistics(mult, event)
    assert list(stats.multiplicities) == [1, 2, 3]
    moved = np.asarray(stats.event_counts, dtype=np.float64) + np.array([n2, n3 - n2, -n3])
    expected = correct_multiplicity_for_efficiency(dataclasses.replace(stats, event_counts=moved), 0.8, 0.02)
    assert mine.corrected == pytest.approx(expected.pme, abs=1e-12)
    assert mine.corrected_err_efficiency == pytest.approx(expected.pme_err_efficiency, rel=1e-9)
    assert mine.corrected_err_statistical > 0
    # nothing assigned: the observed PME
    none = pme_without_assigned_channels(mult, event, result, ())
    assert none.pme == pytest.approx(M / T, abs=1e-15)
    assert none.removed == {2: 0.0, 3: 0.0}
    # a channel counts only with the numbers asked for
    assert pme_without_assigned_channels(mult, event, result, (2,)).pme == none.pme
    # without any decay channel (the tile's large number then): the same, without a channel count
    from lime_apt.analysis.dissociation import pme_nothing_taken_out

    observed = pme_nothing_taken_out(mult, event, n_groups=result.of(2).n_groups)
    assert (observed.pme, observed.pme_err, observed.removed) == (none.pme, none.pme_err, none.removed)
    assert observed.pme_err > 0
    corrected = pme_nothing_taken_out(mult, event, efficiency=0.8, efficiency_err=0.02)
    expected = correct_multiplicity_for_efficiency(stats, 0.8, 0.02)
    assert corrected.corrected == pytest.approx(expected.pme, abs=1e-12)
    assert corrected.corrected_err_efficiency == pytest.approx(expected.pme_err_efficiency, rel=1e-9)


def test_peak_memory_does_not_grow_with_the_mixes():
    """The control is walked in blocks, per (label, group) only two
    integers stay; ten mixes need no more memory than one."""
    import tracemalloc

    ranges = sd.ranges(F)
    m_n, mult, event = sd.dataset(60_000, decays=500, seed=8, rel_fwhm=F)
    channels = decay_channels(ranges).channels
    i, j = event_pairs(mult, event)
    block = 1 << 13
    peaks = {}
    for mixes in (1, 10):
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            base = tracemalloc.get_traced_memory()[0]
            decay_channel_excess(m_n, event, mult, i, j, channels, ranges, F, (2, 3), mixes=mixes, block_size=block, n_threads=1)
            peaks[mixes] = tracemalloc.get_traced_memory()[1] - base
        finally:
            tracemalloc.stop()
    assert peaks[10] < 1.15 * peaks[1] + 300_000, peaks
    # per-event arrays of the control (~40 bytes per event) and a few hundred bytes per pair of a block
    assert peaks[10] < 40 * int(event.max()) + 600 * block + 3_000_000, peaks


def test_a_peak_wider_than_its_window_is_left_out_with_its_reason():
    """The exploration for the peak-width report kept such peaks and measured the window instead
    of the peak (on a measured dataset two Te peaks, which made the median width too small). Here: ranges of +-0.3 sigma give Nb+ (sigma 0.16 Da) a window of +-0.15 Da, inside
    which it does not fall to half its maximum."""
    from lime_apt.analysis.dissociation import estimate_relative_peak_width

    m_n, _, _ = sd.dataset(60_000, decays=0, seed=9, rel_fwhm=F)
    wide = estimate_relative_peak_width(m_n, sd.ranges(F))
    assert [p[0] for p in wide.peaks] == ["27Al+", "59Co+", "93Nb+"]
    assert wide.value == pytest.approx(F, rel=0.1)
    narrow = estimate_relative_peak_width(m_n, sd.ranges(F, half_width=0.3))
    assert "93Nb+" not in [p[0] for p in narrow.peaks]
    assert ("93Nb+", "does not fall to half its maximum within its window") in narrow.skipped
    assert narrow.value == pytest.approx(F, rel=0.15)
