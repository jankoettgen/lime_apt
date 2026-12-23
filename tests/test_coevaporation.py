"""Tests for lime_apt.analysis.coevaporation.coevaporation_analysis."""

import numpy as np

from lime_apt.analysis.coevaporation import coevaporation_analysis


def test_exact_random_assignment_gives_small_residuals_and_no_significance():
    # 2 species, multiplicity 2, 1000 events assigned exactly according to
    # the true multinomial probabilities for p0=0.6, p1=0.4 -- no injected
    # correlation, so the fit should look unremarkable.
    rng = np.random.default_rng(0)
    n_events = 1000
    p0, p1 = 0.6, 0.4
    p_combo = {(0, 0): p0 * p0, (0, 1): 2 * p0 * p1, (1, 1): p1 * p1}
    keys = list(p_combo.keys())
    probs = [p_combo[k] for k in keys]
    choice = rng.choice(len(keys), size=n_events, p=probs)

    species_index = np.empty(n_events * 2, dtype=int)
    mult = np.full(n_events * 2, 2)
    event = np.repeat(np.arange(n_events), 2)
    for i, c in enumerate(choice):
        species_index[2 * i : 2 * i + 2] = keys[c]

    result = coevaporation_analysis(species_index, mult, event, n_species=2, multiplicity=2)

    assert result.combinations.shape[0] == 3  # (0,0), (0,1), (1,1)
    assert np.all(np.abs(result.residual) < 3.0)
    assert result.p_value > 0.05


def test_forced_coevaporation_combination_stands_out():
    # 300 "background" events with species drawn independently and
    # uniformly from {0,1,2}, plus 700 events forced to combination (0,1):
    # a strong, artificial coincidence no independent draw would produce.
    rng = np.random.default_rng(1)
    background = rng.integers(0, 3, size=(300, 2))
    forced = np.tile(np.array([0, 1]), (700, 1))
    combos = np.vstack([background, forced])

    n_events = combos.shape[0]
    species_index = combos.reshape(-1)
    mult = np.full(n_events * 2, 2)
    event = np.repeat(np.arange(n_events), 2)

    result = coevaporation_analysis(species_index, mult, event, n_species=3, multiplicity=2)

    keys = [tuple(c) for c in result.combinations.tolist()]
    idx = keys.index((0, 1))

    assert result.observed[idx] > result.expected[idx]
    assert result.residual[idx] == np.max(result.residual)
    assert result.residual[idx] > 15.0
    assert result.p_value < 1e-10


def test_single_species_has_exactly_one_combination():
    # only one species exists, so every event's combination is identical:
    # p=1 for that combination, making its variance (and thus residual)
    # exactly the degenerate 0/0.
    n_events = 50
    species_index = np.zeros(n_events * 3, dtype=int)
    mult = np.full(n_events * 3, 3)
    event = np.repeat(np.arange(n_events), 3)

    result = coevaporation_analysis(species_index, mult, event, n_species=1, multiplicity=3)

    assert result.combinations.tolist() == [[0, 0, 0]]
    assert result.observed.tolist() == [n_events]
    assert result.expected.tolist() == [float(n_events)]
    assert result.enrichment.tolist() == [1.0]
    assert np.isnan(result.residual[0])
    assert result.df == 0
    assert np.isnan(result.p_value)
    assert result.chi2 == 0.0
    assert result.chi2_per_event == 0.0


def test_include_unranged_both_states():
    # event 0: both ions species 0 (mult 2); event 1: species 0 and an
    # unranged ion (-1)
    species_index = np.array([0, 0, 0, -1])
    mult = np.array([2, 2, 2, 2])
    event = np.array([0, 0, 1, 1])

    excluded = coevaporation_analysis(
        species_index, mult, event, n_species=2, multiplicity=2, include_unranged=False
    )
    assert excluded.combinations.tolist() == [[0, 0]]
    assert excluded.observed.tolist() == [1]

    included = coevaporation_analysis(
        species_index, mult, event, n_species=2, multiplicity=2, include_unranged=True
    )
    # unranged counts as pseudo-species index n_species=2
    assert included.combinations.tolist() == [[0, 0], [0, 2]]
    assert included.observed.tolist() == [1, 1]


def _events_with_unranged_and_ambiguous():
    rng = np.random.default_rng(5)
    species_index = rng.choice([0, 1, -1, -2], size=4000, p=[0.4, 0.3, 0.15, 0.15])
    return species_index, np.full(4000, 2), np.repeat(np.arange(2000), 2)


def test_unranged_and_ambiguous_ions_are_separate_pseudo_species(tmp_path=None):
    """Issue #85: with `include_unranged`, unranged (-1) is the pseudo-species `n_species`,
    ambiguous (-2) the one after it; their counts match a NumPy count of the sorted pairs."""
    species_index, mult, event = _events_with_unranged_and_ambiguous()
    result = coevaporation_analysis(species_index, mult, event, n_species=2, multiplicity=2, include_unranged=True)
    mapped = np.where(species_index == -1, 2, np.where(species_index == -2, 3, species_index)).reshape(-1, 2)
    mapped.sort(axis=1)
    pairs, counts = np.unique(mapped, axis=0, return_counts=True)
    observed = {tuple(c): int(n) for c, n in zip(result.combinations.tolist(), result.observed)}
    assert {tuple(p): int(n) for p, n in zip(pairs.tolist(), counts)} == {k: v for k, v in observed.items() if v}
    assert result.combinations.max() == 3 and (result.combinations == 2).any() and (result.combinations == 3).any()


def test_without_ambiguous_ions_the_result_is_that_of_one_unranged_pseudo_species():
    species_index, mult, event = _events_with_unranged_and_ambiguous()
    species_index = np.where(species_index == -2, -1, species_index)
    result = coevaporation_analysis(species_index, mult, event, n_species=2, multiplicity=2, include_unranged=True)
    assert result.combinations.max() == 2
    assert result.df == result.combinations.shape[0] - 1 - 2


def test_events_with_an_unranged_or_an_ambiguous_ion_are_dropped_without_include_unranged():
    species_index, mult, event = _events_with_unranged_and_ambiguous()
    result = coevaporation_analysis(species_index, mult, event, n_species=2, multiplicity=2)
    clean = (species_index.reshape(-1, 2) >= 0).all(axis=1)
    assert result.observed.sum() == clean.sum()
