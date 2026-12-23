"""Reference: which species evaporate together, against independent evaporation.

Tab "Co-evaporation". Fast version: `lime_apt.analysis.coevaporation.coevaporation_analysis`.
Method: docs/user_guide.md#coevaporation-method.

The p-value of the overall statistic (chi-squared distribution with `df` degrees of freedom) is
not computed here: NumPy has no incomplete gamma function. Everything it is made from is.
"""

from itertools import combinations_with_replacement
from math import factorial

import numpy as np


def coevaporation_analysis(species_index, mult, event, n_species, multiplicity, min_expected=1.0):
    """Observed and expected number of events for every combination of species.

    Only events of exactly `multiplicity` ions, all of them ranged. A combination is the species
    of the ions of an event without their order, e.g. (Al, Al, Ni) for a triple.

    Null hypothesis (methods 6.1, 6.2): every ion of such an event is drawn independently, species
    s with its share p_s among the ions of these events. For a combination with c_s ions of
    species s:

        p        = multiplicity! / prod_s(c_s!) * prod_s(p_s**c_s)        multinomial probability
        expected = p * events
        residual = (observed - expected) / sqrt(expected * (1 - p))       (methods 6.3)
        chi2     = sum (observed - expected)**2 / expected                (methods 6.4)
    """
    of_multiplicity = mult == multiplicity
    species, event = species_index[of_multiplicity], event[of_multiplicity]
    events_with_an_unranged_ion = np.unique(event[species < 0])
    complete = ~np.isin(event, events_with_an_unranged_ion)
    species = species[complete]

    n_events = species.size // multiplicity
    species_of_event = np.sort(species.reshape(n_events, multiplicity), axis=1)  # one row per event
    seen, times_seen = np.unique(species_of_event, axis=0, return_counts=True)
    observed_of = {tuple(combination): n for combination, n in zip(seen.tolist(), times_seen.tolist(), strict=True)}
    p_species = np.bincount(species, minlength=n_species) / species.size

    combinations, observed, expected, probability = [], [], [], []
    n_dropped, dropped_expected = 0, 0.0
    for combination in combinations_with_replacement(range(n_species), multiplicity):
        ions_of_species = np.bincount(combination, minlength=n_species)
        orderings = factorial(multiplicity) / np.prod([factorial(c) for c in ions_of_species])
        p = orderings * np.prod(p_species**ions_of_species)
        n_observed = observed_of.get(combination, 0)
        if n_observed > 0 or p * n_events >= min_expected:
            combinations.append(combination)
            observed.append(n_observed)
            expected.append(p * n_events)
            probability.append(p)
        else:  # never seen and hardly expected: not listed, but counted
            n_dropped += 1
            dropped_expected += p * n_events

    observed, expected, probability = np.array(observed), np.array(expected), np.array(probability)
    with np.errstate(divide="ignore", invalid="ignore"):
        residual = (observed - expected) / np.sqrt(expected * (1 - probability))
        enrichment = observed / expected
    chi2 = np.sum((observed - expected) ** 2 / expected)
    return {
        "combinations": np.array(combinations),
        "observed": observed,
        "expected": expected,
        "residual": residual,
        "enrichment": enrichment,
        "n_dropped": n_dropped,
        "dropped_expected": dropped_expected,
        "chi2": chi2,
        # The species shares are estimated from the same ions: n_species - 1 further degrees of freedom go.
        "df": len(combinations) - 1 - (n_species - 1),
        "chi2_per_event": chi2 / n_events,
    }
