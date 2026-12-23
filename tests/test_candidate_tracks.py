"""Tracks whose parent is not in the range file (issue #26, part 2, stage A): a synthetic channel
without its parent in the range file is found with its number of decays; without decays nothing is
found; the threshold comes from the null samples. Every candidate above the screening threshold is
counted exactly, however many there are (issue #101): more than 15 decaying channels are all found,
and the numbers do not depend on the thread count."""


import numpy as np
import pytest
import synthetic_dissociation as sd

from lime_apt.analysis.decay_tracks import decay_channels
from lime_apt.analysis.dissociation import (
    SIGNAL_Z,
    candidate_channels,
    candidate_track_search,
    decay_channel_excess,
)
from lime_apt.core.pairs import event_pairs

F = 4e-3


def test_candidates_are_the_pairs_of_ranged_ions_whose_parent_is_not_ranged():
    with_parent = sd.ranges(F)
    without = sd.ranges(F, with_parent=False)
    labels = [c.label for c in candidate_channels(without, decay_channels(without).channels)]
    assert "CoNb 2+ -> Co+ + Nb+" in labels
    assert "Al2 2+ -> Al+ + Al+" not in labels  # degenerate: both fragments at the parent's m/n
    known = decay_channels(with_parent).channels
    assert "CoNb 2+ -> Co+ + Nb+" not in [c.label for c in candidate_channels(with_parent, known)]
    assert all(c.parent.charge <= 3 for c in candidate_channels(without))


def test_a_channel_without_its_parent_in_the_range_file_is_found():
    ranges = sd.ranges(F, with_parent=False)
    known = decay_channels(ranges).channels
    assert known == ()
    candidates = candidate_channels(ranges, known)
    for seed in range(3):
        m_n, mult, event = sd.dataset(50_000, decays=1500, seed=50 + seed, rel_fwhm=F)
        i, j = event_pairs(mult, event)
        search = candidate_track_search(m_n, event, mult, i, j, known, candidates, ranges, F)
        found = [c.channel.label for c in search.found]
        assert found == ["CoNb 2+ -> Co+ + Nb+"], [(c.channel.label, c.excess.track) for c in search.candidates]
        # the same number as when the parent is ranged and the channel known
        reference = decay_channel_excess(m_n, event, mult, i, j, decay_channels(sd.ranges(F)).channels,
                                         ranges, F, (2,)).of(2).channels[0]  # fmt: skip
        (hit,) = search.found
        assert abs(hit.excess.track.value - reference.track.value) < 3 * reference.track.error
        assert search.threshold >= SIGNAL_Z
        assert len(hit.null_z) == 3 and max(abs(z) for z in hit.null_z) < 4


def test_without_decays_nothing_is_found():
    ranges = sd.ranges(F, with_parent=False)
    known = decay_channels(ranges).channels
    candidates = candidate_channels(ranges, known)
    for seed in range(4):
        m_n, mult, event = sd.dataset(50_000, decays=0, seed=60 + seed, rel_fwhm=F)
        i, j = event_pairs(mult, event)
        search = candidate_track_search(m_n, event, mult, i, j, known, candidates, ranges, F)
        assert search.found == ()
        assert search.null_z_max < SIGNAL_Z


def test_peak_at_the_parent_m_n_against_the_local_background():
    from lime_apt.analysis.decay_tracks import ion
    from lime_apt.analysis.dissociation import parent_peaks

    rng = np.random.default_rng(1)
    parent = ion("CoNb", 2)
    mz = parent.mass_to_charge
    flat = rng.uniform(40.0, 110.0, 400_000)
    peak = mz * (1 + F / 2.3548 * rng.standard_normal(3000))
    (with_peak,) = parent_peaks(np.concatenate([flat, peak]).astype(np.float32), [parent], F)
    (without,) = parent_peaks(flat.astype(np.float32), [parent], F)
    assert with_peak.excess == pytest.approx(3000, abs=5 * with_peak.error)
    assert with_peak.z > 20
    assert abs(without.z) < 4 and not without.uneven
    # a linear slope cancels in the two side bands; a peak in one of them is flagged
    from lime_apt.analysis.dissociation import parent_peak_windows

    _, _, above = parent_peak_windows(parent, F)
    neighbour = 0.5 * (above[0] + above[1]) + 0.02 * rng.standard_normal(3000)
    (uneven,) = parent_peaks(np.concatenate([flat, neighbour]).astype(np.float32), [parent], F)
    assert uneven.uneven
    # on a range: the window or a side band touches one
    (ranged,) = parent_peaks(flat.astype(np.float32), [parent], F, sd.ranges(F))
    assert ranged.on_range
    (free,) = parent_peaks(flat.astype(np.float32), [parent], F, sd.ranges(F, with_parent=False))
    assert not free.on_range


def test_a_window_on_a_range_is_not_evaluable_and_shows_no_number():
    """The window at CoNb 2+ lies on its own range when that is in the file: the ions of the range
    are counted, so the cell says "on a range, not evaluable" and keeps the number in its tooltip.
    A side band on a range is a note beside the number."""
    from lime_apt.analysis.decay_tracks import ion
    from lime_apt.analysis.dissociation import ParentPeak, parent_peaks
    from lime_apt.app.decay_channels_panel import NOT_EVALUABLE, peak_cell

    rng = np.random.default_rng(2)
    m_n = rng.uniform(40.0, 110.0, 200_000).astype(np.float32)
    parent = ion("CoNb", 2)
    (on,) = parent_peaks(m_n, [parent], F, sd.ranges(F))
    assert on.on_range
    text, tip = peak_cell(on)
    assert text == NOT_EVALUABLE
    assert f"{on.excess:+.0f}" in tip and "overlaps a range" in tip
    (off,) = parent_peaks(m_n, [parent], F, sd.ranges(F, with_parent=False))
    assert not off.on_range and not off.band_on_range
    text, tip = peak_cell(off)
    assert text.startswith(f"{off.excess:+.0f} ±") and "σ" in text
    band = ParentPeak((75.0, 76.0), 100, 100, False, 50, 50, band_on_range=True)
    assert peak_cell(band)[0].endswith("side band on a range")


def _fragments(channel) -> frozenset[str]:
    return frozenset(ion.label.rstrip("+ 0123456789") for ion in (channel.fragment_a, channel.fragment_b))


def test_more_than_fifteen_decaying_candidates_are_all_found():
    """18 of the 21 candidates of seven monoisotopic elements decay (issue #101): all 18 are found,
    none of the other three. The old search counted only the 15 best of the screening exactly and
    found exactly 15 in each of these seeds."""
    ranges = sd.many_ranges()
    known = decay_channels(ranges).channels
    candidates = candidate_channels(ranges, known)
    assert len(candidates) == 21
    decaying = {frozenset(p) for p in sd.MANY_DECAYING}
    assert len(decaying) == 18
    for seed in (1, 2, 3):
        m_n, mult, event = sd.many_dataset(60_000, 800, seed)
        i, j = event_pairs(mult, event)
        search = candidate_track_search(m_n, event, mult, i, j, known, candidates, ranges, sd.MANY_FWHM)
        assert {_fragments(c.channel) for c in search.found} == decaying, seed


def test_the_search_does_not_depend_on_the_thread_count():
    """One thread against several (3, over small blocks): every number the same, bit for bit. The
    count is fixed here, not read from the free memory of the machine the test runs on."""
    ranges = sd.many_ranges()
    known = decay_channels(ranges).channels
    candidates = candidate_channels(ranges, known)
    m_n, mult, event = sd.many_dataset(60_000, 800, 4)
    i, j = event_pairs(mult, event)
    block = 4096
    assert -(-int(np.count_nonzero(mult[i] == 2)) // block) > 1  # several blocks, or the threads share nothing
    runs = [
        candidate_track_search(m_n, event, mult, i, j, known, candidates, ranges, sd.MANY_FWHM, n_threads=n, block_size=block)
        for n in (1, 3)
    ]
    one, default = runs
    assert len(one.candidates) == len(default.candidates) > 15
    assert (one.threshold, one.null_z_max, one.n_real_pairs) == (default.threshold, default.null_z_max, default.n_real_pairs)
    for a, b in zip(one.candidates, default.candidates, strict=True):
        assert a.channel == b.channel and a.found == b.found and a.null_z == b.null_z
        assert (a.excess.track, a.excess.naive_band, a.excess.node, a.excess.parent_end) == (
            b.excess.track, b.excess.naive_band, b.excess.node, b.excess.parent_end)  # fmt: skip
        assert np.array_equal(a.excess.net, b.excess.net, equal_nan=True)
        assert np.array_equal(a.excess.net_error, b.excess.net_error, equal_nan=True)
        assert a.excess.rating == b.excess.rating
        assert a.mirror == b.mirror


def test_mirror_test_is_positive_on_a_track_and_consistent_with_zero_without_one():
    """`mirror_test` (issue #101): with 1500 decays of CoNb 2+ (not ranged) the band of the exact
    track holds them and its mirror image next to nothing (measured: -3 to -7 pairs against about 1110
    on the track; difference 33 to 34 sigma over six
    seeds); without decays every candidate's difference is consistent with zero (measured: |z| at
    most 1.6 over 18 readings)."""
    from lime_apt.analysis.dissociation import mirror_test

    ranges = sd.ranges(F, with_parent=False)
    candidates = candidate_channels(ranges, decay_channels(ranges).channels)
    conb = next(k for k, c in enumerate(candidates) if c.label == "CoNb 2+ -> Co+ + Nb+")
    for seed in range(3):
        m_n, mult, event = sd.dataset(50_000, decays=1500, seed=70 + seed, rel_fwhm=F)
        i, j = event_pairs(mult, event, 2, 2)
        result = mirror_test(m_n, event, i, j, candidates, ranges, F)[conb]
        assert result.difference.z > 10
        assert result.exact.value > 10 * result.exact.error and abs(result.mirror.value) < 0.02 * result.exact.value
        assert result.difference.value == pytest.approx(result.exact.value - result.mirror.value)
        m_n, mult, event = sd.dataset(50_000, decays=0, seed=80 + seed, rel_fwhm=F)
        i, j = event_pairs(mult, event, 2, 2)
        for r in mirror_test(m_n, event, i, j, candidates, ranges, F):
            assert abs(r.difference.z) < 3.5


def test_every_candidate_listed_has_its_mirror_test():
    ranges = sd.ranges(F, with_parent=False)
    known = decay_channels(ranges).channels
    m_n, mult, event = sd.dataset(50_000, decays=1500, seed=50, rel_fwhm=F)
    i, j = event_pairs(mult, event)
    search = candidate_track_search(m_n, event, mult, i, j, known, candidate_channels(ranges, known), ranges, F)
    assert search.candidates and all(c.mirror is not None for c in search.candidates)
    (hit,) = search.found
    assert hit.mirror.difference.z > 10


