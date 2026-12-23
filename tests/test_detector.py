"""Tests for lime_apt.analysis.detector: event-mixing g(r) and successive single hits."""

import numpy as np
import pytest

from lime_apt.analysis.correlation import _forward_fill_first_ion
from lime_apt.analysis.detector import (
    multiples_vs_successive_singles,
    pair_correlation,
    pairs_in_multiplicity_range,
    successive_single_pairs,
)
from lime_apt.core.pairs import CONTROL_MIXES, event_mixing_control_pairs, event_pairs


def _events(multiplicities):
    """Per-ion `mult`, `event` and first-ion index for a sequence of event multiplicities."""
    ipp = np.asarray(multiplicities)
    mult = np.repeat(ipp, ipp)
    event = np.repeat(np.arange(ipp.size), ipp)
    starts = np.r_[0, np.cumsum(ipp)[:-1]]
    return mult, event, starts


def _uncorrelated(rng, multiplicities, half_width=30.0):
    """Every ion's detector position drawn independently and uniformly."""
    mult, event, _ = _events(multiplicities)
    det_x = rng.uniform(-half_width, half_width, mult.size)
    det_y = rng.uniform(-half_width, half_width, mult.size)
    return det_x, det_y, mult, event


# --- event-mixing control pairs ----------------------------------------------------------------


def test_event_mixing_control_pairs_obey_every_rule():
    """Never from one event, both events of the same multiplicity, never a single-hit event,
    partner within the window counted in multi-hit events, the first ion from the real pair's
    own event and the second from its partner (each at a random position, see
    test_event_mixing_draws_both_positions_at_random), and one control pair per real pair of
    every event that has a partner."""
    rng = np.random.default_rng(0)
    # Mostly singles and doubles, some triples, and one lone 6-fold event that can have no
    # partner of its own multiplicity at all.
    ipp = rng.choice([1, 1, 1, 2, 2, 3], size=3000)
    ipp[1500] = 6
    mult, event, _ = _events(ipp)
    i, j = event_pairs(mult, event)
    window = 20

    a, b, used, n_without_partner = event_mixing_control_pairs(event, i, j, window, rng)

    assert np.all(event[a] != event[b])
    assert np.all(mult[a] == mult[b])
    assert np.all(mult[a] >= 2)
    multi_events = np.flatnonzero(ipp >= 2)
    multi_index = np.full(ipp.size, -1)
    multi_index[multi_events] = np.arange(multi_events.size)
    assert np.all(np.abs(multi_index[event[a]] - multi_index[event[b]]) <= window)
    # a comes from the real pair's own event, b from that event's partner.
    assert np.array_equal(event[a], event[i[used]])
    # The used real pairs and the control pairs have exactly the same multiplicity mix.
    assert np.array_equal(np.sort(mult[i[used]]), np.sort(mult[a]))
    assert not np.any(mult[i[used]] == 6)

    assert n_without_partner == 1  # the lone 6-fold event
    pairs_of_lone_event = 6 * 5 // 2
    assert a.size == i.size - pairs_of_lone_event


def test_event_mixing_draws_both_positions_at_random():
    """Both control ions sit at a random position within their event, not at the real pair's
    positions k/l: ions within an event are sorted by time of flight, and fixed positions copy
    that ordering into the control. Over many draws, every position of a 3-fold event turns up
    on both sides about equally often (1/3 each), whereas the real pairs (k < l) never put the
    last ion first."""
    rng = np.random.default_rng(7)
    mult, event, starts = _events([3] * 3000)
    i, j = event_pairs(mult, event)

    a, b, _, _ = event_mixing_control_pairs(event, i, j, 50, rng)

    for side in (a, b):
        share = np.bincount(side - starts[event[side]], minlength=3) / side.size
        assert np.allclose(share, 1 / 3, atol=0.02), share
    assert not np.any(i - starts[event[i]] == 2)  # the real pairs' first ion is never the last


def test_event_mixing_does_not_clip_partners_onto_the_first_or_last_event():
    """Near the dataset's edges the partner comes only from candidates that exist -- the old
    random control clipped out-of-range draws onto the first/last event instead, piling up
    its partners there."""
    rng = np.random.default_rng(1)
    mult, event, _ = _events([2] * 400)
    i, j = event_pairs(mult, event)

    partners = np.concatenate(
        [event[event_mixing_control_pairs(event, i, j, 50, rng)[1]] for _ in range(50)]
    )
    counts = np.bincount(partners, minlength=400)
    # Event 0 can only be picked by the 50 events after it, so it is picked no more often
    # than an interior event (about 35 vs. 50 times here); clipping would make it the
    # partner of every draw that fell off the start as well, several times more often.
    assert 0 < counts[0] < 1.2 * np.median(counts[100:300])


def test_events_without_partner_are_excluded_from_both_distributions():
    rng = np.random.default_rng(2)
    ipp = rng.choice([1, 2, 2, 3], size=2000)
    ipp[1000] = 7  # lone: no partner
    det_x, det_y, mult, event = _uncorrelated(rng, ipp)
    i, j = event_pairs(mult, event)

    result = pair_correlation(det_x, det_y, event, i, j, bins=np.linspace(0, 100, 11), window=30)

    lone_pairs = 7 * 6 // 2
    assert result.n_events_without_partner == 1
    assert result.n_pairs_excluded == lone_pairs
    assert result.real_hist.sum() == i.size - lone_pairs  # excluded from the real side too
    assert result.control_hist.sum() == CONTROL_MIXES * (i.size - lone_pairs)


# --- g(r) ---------------------------------------------------------------------------------------


def test_g_is_one_within_its_own_scatter_for_uncorrelated_events():
    """Positions drawn independently for every ion: the real and control distributions differ
    only by counting noise, so over several seeds g(r) stays within a few error bars of 1 and
    its mean over the seeds is close to 1 in every bin."""
    bins = np.linspace(0, 60, 9)
    gs = []
    for seed in range(5):
        rng = np.random.default_rng(100 + seed)
        det_x, det_y, mult, event = _uncorrelated(rng, rng.choice([1, 2, 2, 3], size=20_000))
        i, j = event_pairs(mult, event)
        result = pair_correlation(det_x, det_y, event, i, j, bins=bins, seed=seed)
        assert np.all(result.real_hist > 150)
        assert np.all(np.abs(result.g - 1) < 4 * result.g_err)
        gs.append(result.g)
    assert np.all(np.abs(np.mean(gs, axis=0) - 1) < 0.08)


def test_g_exceeds_one_at_small_r_for_correlated_events():
    """Every ion of an event lands within +/-0.5 mm of the event's first ion: the real pairs
    cluster at small r far beyond what ions of different events show."""
    rng = np.random.default_rng(3)
    ipp = rng.choice([2, 3], size=5000)
    mult, event, _ = _events(ipp)
    centre_x = np.repeat(rng.uniform(-30, 30, ipp.size), ipp)
    centre_y = np.repeat(rng.uniform(-30, 30, ipp.size), ipp)
    det_x = centre_x + rng.uniform(-0.5, 0.5, mult.size)
    det_y = centre_y + rng.uniform(-0.5, 0.5, mult.size)
    i, j = event_pairs(mult, event)

    result = pair_correlation(det_x, det_y, event, i, j, bins=np.linspace(0, 40, 41))

    assert result.g[0] > 10


def test_g_err_uses_both_histograms():
    rng = np.random.default_rng(4)
    det_x, det_y, mult, event = _uncorrelated(rng, [2] * 2000, half_width=10)
    i, j = event_pairs(mult, event)

    result = pair_correlation(det_x, det_y, event, i, j, bins=np.linspace(0, 20, 8))

    counted = (result.real_hist > 0) & (result.control_hist > 0)
    expected = result.g[counted] * np.sqrt(
        1.0 / result.real_hist[counted] + 1.0 / result.control_hist[counted]
    )
    assert np.allclose(result.g_err[counted], expected)


def test_pair_correlation_with_no_real_pairs_gives_an_empty_not_raising_result():
    """A dataset with no multi-hit events (every ion its own event) has no real pairs:
    all-NaN g, nothing to plot, no exception (a regression that once ended in a blocking
    error dialog, see test_app.py)."""
    rng = np.random.default_rng(5)
    det_x, det_y, _, event = _uncorrelated(rng, [1] * 200)
    i = j = np.empty(0, dtype=np.int32)

    result = pair_correlation(det_x, det_y, event, i, j, bins=np.linspace(0, 40, 10))

    assert result.real_hist.sum() == 0
    assert result.control_hist.sum() == 0
    assert np.all(np.isnan(result.g))


# --- successive single hits -------------------------------------------------------------------


def test_successive_single_pairs_match_a_hand_worked_example():
    """Events (multiplicity : raw pslep of its first ion):
        e0 1:0  e1 1:1  e2 1:3  e3 2:1  e4 1:2  e5 1:1  e6 1:9  e7 1:1
    With N = 3: (e0,e1) pslep 1, (e1,e2) pslep 3 -- in. (e2,e3) and (e3,e4) involve the
    multiple e3 -- out, and (e2,e4) is never considered: they are not directly successive.
    (e4,e5) pslep 1 -- in. (e5,e6) pslep 9 > N -- out. (e6,e7) pslep 1 -- in. e7 is the last
    event and has no successor."""
    ipp = np.array([1, 1, 1, 2, 1, 1, 1, 1])
    pslep_per_event = np.array([0, 1, 3, 1, 2, 1, 9, 1])
    mult, event, starts = _events(ipp)
    raw_pslep = np.zeros(mult.size, dtype=np.int64)
    raw_pslep[starts] = pslep_per_event

    a, b = successive_single_pairs(event, raw_pslep, max_pulse_gap=3)

    assert list(zip(event[a].tolist(), event[b].tolist())) == [(0, 1), (1, 2), (4, 5), (6, 7)]
    assert np.array_equal(a, starts[event[a]])  # single-hit events: the only ion
    a1, b1 = successive_single_pairs(event, raw_pslep, max_pulse_gap=1)
    assert list(zip(event[a1].tolist(), event[b1].tolist())) == [(0, 1), (4, 5), (6, 7)]


def test_successive_single_pairs_refuse_a_forward_filled_pslep():
    """The forward-filled pslep repeats the first ion's value on every later ion of a
    multi-hit event; taking it for the raw field would go unnoticed, so it is refused."""
    mult, event, starts = _events([1, 2, 1, 3, 1])
    raw_pslep = np.zeros(mult.size, dtype=np.int64)
    raw_pslep[starts] = [0, 4, 1, 2, 1]
    filled = _forward_fill_first_ion(raw_pslep, event)
    assert not np.array_equal(filled, raw_pslep)  # the test data has something to fill

    successive_single_pairs(event, raw_pslep, max_pulse_gap=5)  # raw: fine
    with pytest.raises(ValueError, match="raw pslep"):
        successive_single_pairs(event, filled, max_pulse_gap=5)


def test_both_curves_have_area_one_on_the_same_bins():
    rng = np.random.default_rng(6)
    ipp = rng.choice([1, 1, 1, 2, 3], size=10_000)
    det_x, det_y, mult, event = _uncorrelated(rng, ipp)
    starts = np.r_[0, np.cumsum(ipp)[:-1]]
    raw_pslep = np.zeros(mult.size, dtype=np.int64)
    raw_pslep[starts] = rng.integers(1, 20, ipp.size)
    i, j = event_pairs(mult, event)
    bins = np.linspace(0, 90, 46)

    result = multiples_vs_successive_singles(
        det_x, det_y, event, raw_pslep, i, j, bins, max_pulse_gap=10
    )

    widths = np.diff(result.bin_edges)
    assert np.isclose(np.sum(result.multiple_density * widths), 1.0)
    assert np.isclose(np.sum(result.single_density * widths), 1.0)
    assert result.n_multiple_pairs == i.size
    assert result.n_single_pairs == successive_single_pairs(event, raw_pslep, 10)[0].size


# --- multiplicity range (issue #30) --------------------------------------------------------------


def _mixed_multiplicity_dataset(seed=0):
    rng = np.random.default_rng(seed)
    ipp = rng.choice([1, 1, 2, 2, 3, 3, 4], size=4000)
    mult, event, _ = _events(ipp)
    det_x = rng.uniform(-30.0, 30.0, mult.size)
    det_y = rng.uniform(-30.0, 30.0, mult.size)
    raw_pslep = np.zeros(mult.size, dtype=np.uint32)
    starts = np.r_[0, np.cumsum(ipp)[:-1]]
    raw_pslep[starts] = rng.integers(1, 4, size=ipp.size)
    i, j = event_pairs(mult, event)
    return det_x, det_y, mult, event, raw_pslep, i, j


def _assert_equal_results(a, b):
    assert set(vars(a)) == set(vars(b))
    for name, value in vars(a).items():
        if isinstance(value, np.ndarray):
            assert value.tobytes() == vars(b)[name].tobytes(), name
        else:
            assert value == vars(b)[name], name


def test_full_multiplicity_range_gives_the_identical_pair_correlation():
    det_x, det_y, mult, event, _, i, j = _mixed_multiplicity_dataset()
    bins = np.linspace(0, 90, 46)
    without = pair_correlation(det_x, det_y, event, i, j, bins=bins, seed=3)
    full = pair_correlation(det_x, det_y, event, i, j, bins=bins, seed=3, multiplicity_range=(2, int(mult.max())))
    # Only the recorded range differs; every number is bit-identical.
    assert without.multiplicity_range is None and full.multiplicity_range == (2, 4)
    full.multiplicity_range = None
    _assert_equal_results(without, full)


def test_range_3_to_3_uses_only_triples_for_real_and_control_pairs():
    det_x, det_y, mult, event, _, i, j = _mixed_multiplicity_dataset()
    n_events = int(event.max()) + 1
    sizes = np.bincount(event, minlength=n_events)
    fi, fj = pairs_in_multiplicity_range(event, i, j, (3, 3))
    assert fi.size > 0 and np.all(mult[fi] == 3) and np.all(event[fi] == event[fj])
    assert fi.size == 3 * np.count_nonzero(sizes == 3)  # every pair of every triple, no other

    # The same control pairs `pair_correlation` draws for that range: all from triples.
    a, b, used, _ = event_mixing_control_pairs(event, fi, fj, 100, np.random.default_rng(0))
    assert a.size > 0 and np.all(mult[a] == 3) and np.all(mult[b] == 3) and np.all(event[a] != event[b])

    bins = np.linspace(0, 90, 46)
    result = pair_correlation(det_x, det_y, event, i, j, bins=bins, multiplicity_range=(3, 3))
    assert result.real_hist.sum() == np.count_nonzero(used)
    assert result.control_hist.sum() == CONTROL_MIXES * np.count_nonzero(used)
    assert result.n_pairs_excluded == fi.size - np.count_nonzero(used)


def test_multiplicity_range_does_not_change_the_window_of_the_control():
    """The window still counts all multi-hit events (singles excluded, other multiplicities
    included): a triple's partner is at most `window` multi-hit events away."""
    _, _, _mult, event, _, i, j = _mixed_multiplicity_dataset()
    fi, fj = pairs_in_multiplicity_range(event, i, j, (3, 3))
    window = 5
    a, b, _, _ = event_mixing_control_pairs(event, fi, fj, window, np.random.default_rng(1))
    multi_index = np.cumsum(np.bincount(event)[np.arange(event.max() + 1)] >= 2) - 1
    assert np.max(np.abs(multi_index[event[a]] - multi_index[event[b]])) <= window


def test_multiplicity_range_restricts_only_the_multiples_curve():
    det_x, det_y, _mult, event, raw_pslep, i, j = _mixed_multiplicity_dataset()
    bins = np.linspace(0, 90, 46)
    args = (det_x, det_y, event, raw_pslep, i, j, bins)
    plain = multiples_vs_successive_singles(*args, max_pulse_gap=2)
    ranged = multiples_vs_successive_singles(*args, max_pulse_gap=2, multiplicity_range=(3, 4))
    full = multiples_vs_successive_singles(*args, max_pulse_gap=2, multiplicity_range=(2, 4))

    assert ranged.single_density.tobytes() == plain.single_density.tobytes()
    assert ranged.n_single_pairs == plain.n_single_pairs
    assert ranged.multiple_density.tobytes() != plain.multiple_density.tobytes()
    fi, _ = pairs_in_multiplicity_range(event, i, j, (3, 4))
    assert ranged.n_multiple_pairs == fi.size < plain.n_multiple_pairs
    assert ranged.multiplicity_range == (3, 4)

    full.multiplicity_range = None
    _assert_equal_results(plain, full)


def test_an_empty_multiplicity_range_is_refused():
    _, _, _, event, _, i, j = _mixed_multiplicity_dataset()
    with pytest.raises(ValueError):
        pairs_in_multiplicity_range(event, i, j, (4, 3))
