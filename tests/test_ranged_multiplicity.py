"""Tests for the ranged multiplicity variants in lime_apt.analysis.multiplicity."""

import math

import numpy as np

from lime_apt.analysis.multiplicity import (
    multiplicity_statistics_ranged_only,
    multiplicity_statistics_reranged,
)

# Four synthetic events:
#   event 0: mult=3, species_index=[0,-1,1]  -> 2 ranged ions  -> reranged mult 2
#   event 1: mult=2, species_index=[-1,-1]   -> 0 ranged ions  -> dropped entirely
#   event 2: mult=1, species_index=[2]       -> 1 ranged ion   -> reranged mult 1
#   event 3: mult=4, species_index=[0,0,1,-2]-> 3 ranged ions  -> reranged mult 3
MULT = np.array([3, 3, 3, 2, 2, 1, 4, 4, 4, 4])
EVENT = np.array([0, 0, 0, 1, 1, 2, 3, 3, 3, 3])
SPECIES_INDEX = np.array([0, -1, 1, -1, -1, 2, 0, 0, 1, -2])


def test_reranged_ion_distribution():
    stats = multiplicity_statistics_reranged(MULT, EVENT, SPECIES_INDEX)

    # 6 ranged ions total: 1 of reranged mult 1 (event 2), 2 of reranged
    # mult 2 (event 0), 3 of reranged mult 3 (event 3)
    assert list(stats.multiplicities) == [1, 2, 3]
    assert stats.n_ions == 6
    assert list(stats.ion_counts) == [1, 2, 3]
    assert list(stats.ion_fraction) == [1 / 6, 2 / 6, 3 / 6]
    # One event per multiplicity, all of whose (ranged) ions count: m * sqrt(1).
    assert np.allclose(stats.ion_counts_err, [1.0, 2.0, 3.0])


def test_reranged_event_without_ranged_ions_is_dropped():
    stats = multiplicity_statistics_reranged(MULT, EVENT, SPECIES_INDEX)

    # event 1 had zero ranged ions and must not appear: only events 0, 2, 3
    # contribute, one each, to reranged multiplicities 2, 1, 3 respectively.
    assert stats.n_events == 3
    assert list(stats.event_counts) == [1, 1, 1]
    assert list(stats.event_fraction) == [1 / 3, 1 / 3, 1 / 3]


def test_reranged_pme_and_error_over_ranged_ions_only():
    stats = multiplicity_statistics_reranged(MULT, EVENT, SPECIES_INDEX)

    # 5 of the 6 ranged ions have reranged multiplicity > 1 (the 2 from
    # event 0 and the 3 from event 3); only the single ion from event 2
    # does not.
    assert stats.pme == 5 / 6
    # Over events: residuals M_e - 5/6 A_e are 2 - 5/3 = 1/3, 0 - 5/6, 3 - 5/2 = 1/2;
    # sum of squares (4 + 25 + 9) / 36; Var = 3/2 * 38/36 / 6^2.
    assert math.isclose(stats.pme_err, math.sqrt(1.5 * (38 / 36) / 36))


def test_reranged_all_ions_ranged_matches_plain_multiplicity_statistics():
    # with no unranged/ambiguous ions, reranged multiplicity must equal the
    # true multiplicity for every event.
    mult = np.repeat([1, 2, 3], [1, 2, 3])
    event = np.repeat([0, 1, 2], [1, 2, 3])
    species_index = np.zeros(mult.size, dtype=int)  # every ion ranged to species 0

    stats = multiplicity_statistics_reranged(mult, event, species_index)

    assert list(stats.multiplicities) == [1, 2, 3]
    assert stats.n_ions == 6
    assert list(stats.ion_counts) == [1, 2, 3]
    assert stats.n_events == 3


# --- multiplicity_statistics_ranged_only: population restricted to ranged ---
# --- ions, but each ion keeps its TRUE (original) event multiplicity ---


def test_ranged_only_keeps_true_multiplicity():
    stats = multiplicity_statistics_ranged_only(MULT, EVENT, SPECIES_INDEX)

    # Same 6 ranged ions as in the reranged tests above, but each keeps its
    # true multiplicity instead of being reclassified: the 2 surviving ions
    # of event 0 (true mult 3) stay at 3, not 2; the 3 surviving ions of
    # event 3 (true mult 4) stay at 4, not 3. Only event 2's single ion
    # (true mult 1) is unaffected either way.
    assert list(stats.multiplicities) == [1, 3, 4]
    assert stats.n_ions == 6
    assert list(stats.ion_counts) == [1, 2, 3]
    assert list(stats.ion_fraction) == [1 / 6, 2 / 6, 3 / 6]


def test_ranged_only_event_without_ranged_ions_is_dropped():
    stats = multiplicity_statistics_ranged_only(MULT, EVENT, SPECIES_INDEX)

    # event 1 (zero ranged ions) is absent here too, same as for the
    # reranged variant -- but the surviving events keep their true
    # multiplicities 3, 1, 4 instead of being counted as 2, 1, 3.
    assert stats.n_events == 3
    assert list(stats.event_counts) == [1, 1, 1]


def test_ranged_only_differs_from_reranged():
    # Same input, same PME by coincidence in this fixture (both have
    # exactly one ion with a "not multiple" value), but the distributions
    # themselves are different: reranged multiplicity clusters at
    # {1,2,3}, ranged-only true multiplicity at {1,3,4}.
    reranged = multiplicity_statistics_reranged(MULT, EVENT, SPECIES_INDEX)
    ranged_only = multiplicity_statistics_ranged_only(MULT, EVENT, SPECIES_INDEX)

    assert list(reranged.multiplicities) == [1, 2, 3]
    assert list(ranged_only.multiplicities) == [1, 3, 4]
    assert reranged.n_ions == ranged_only.n_ions == 6
