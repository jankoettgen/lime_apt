"""Tests for lime_apt.core.pairs."""

import numpy as np

from lime_apt.core.pairs import count_event_pairs, event_pairs

MULTIPLICITIES = [2, 3, 1, 4]
# ion mult:  [2,2, 3,3,3, 1, 4,4,4,4]
# ion event: [0,0, 1,1,1, 2, 3,3,3,3]
MULT = np.repeat(MULTIPLICITIES, MULTIPLICITIES)
EVENT = np.repeat(np.arange(len(MULTIPLICITIES)), MULTIPLICITIES)


def _to_pair_set(i, j):
    return set(zip(i.tolist(), j.tolist()))


def test_pairs_within_a_single_multi_hit_event():
    # mult=[1,3,2] -> ions [1,3,3,3,2,2], events [0,1,1,1,2,2]
    # event1 (mult 3, ions 1,2,3): 3 pairs; event2 (mult 2, ions 4,5): 1 pair
    mult = np.repeat([1, 3, 2], [1, 3, 2])
    event = np.repeat([0, 1, 2], [1, 3, 2])

    i, j = event_pairs(mult, event)

    assert i.dtype == np.int32
    assert j.dtype == np.int32
    assert np.all(i < j)
    assert _to_pair_set(i, j) == {(1, 2), (1, 3), (2, 3), (4, 5)}


def test_multiplicity_one_events_produce_no_pairs():
    mult = np.array([1, 1, 1])
    event = np.array([0, 1, 2])

    i, j = event_pairs(mult, event)

    assert i.size == 0
    assert j.size == 0
    assert count_event_pairs(mult, event) == 0


def test_pair_count_matches_formula():
    # k*(k-1)/2 per event: 2*1/2=1, 3*2/2=3, 1*0/2=0, 4*3/2=6 -> total 10
    expected = sum(k * (k - 1) // 2 for k in MULTIPLICITIES)
    assert expected == 10

    i, j = event_pairs(MULT, EVENT)

    assert i.size == expected
    assert j.size == expected
    assert count_event_pairs(MULT, EVENT) == expected


def test_all_pairs_stay_within_their_event():
    i, j = event_pairs(MULT, EVENT)
    assert np.all(EVENT[i] == EVENT[j])
    assert np.all(i < j)


def test_min_mult_selects_a_single_multiplicity():
    # only the multiplicity-3 event (ions 2,3,4) contributes
    i, j = event_pairs(MULT, EVENT, min_mult=3, max_mult=3)

    assert _to_pair_set(i, j) == {(2, 3), (2, 4), (3, 4)}
    assert count_event_pairs(MULT, EVENT, min_mult=3, max_mult=3) == 3


def test_mult_range_excludes_low_and_high_multiplicity_events():
    # min_mult=2, max_mult=3 excludes the mult=1 and mult=4 events
    i, j = event_pairs(MULT, EVENT, min_mult=2, max_mult=3)

    expected = {(0, 1)} | {(2, 3), (2, 4), (3, 4)}
    assert _to_pair_set(i, j) == expected
    assert count_event_pairs(MULT, EVENT, min_mult=2, max_mult=3) == 4


def test_many_events_no_quadratic_blowup_from_a_python_loop_per_event():
    # Runtime is O(n_ions * max_multiplicity) -- linear in ion count, not
    # quadratic in event size or count, and without the per-event Python
    # overhead a loop over 200,000 events would add, since the only
    # Python-level loop here is over the pair gap d (bounded by max
    # multiplicity - 1), each iteration one vectorized O(n_ions) pass.
    n_events = 200_000
    multiplicities = [2] * n_events
    mult = np.repeat(multiplicities, multiplicities)
    event = np.repeat(np.arange(n_events), multiplicities)

    i, _j = event_pairs(mult, event)

    assert i.size == n_events  # one pair per multiplicity-2 event
    assert count_event_pairs(mult, event) == n_events
