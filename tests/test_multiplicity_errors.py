"""Issue #31 follow-up: the multiplicity errors are taken over events, and they must match the
actual scatter of the quantity over many simulated datasets with a known event structure.

Each simulated dataset draws a Poisson number of events, each event's multiplicity from a
fixed distribution, and builds the per-ion `mult`/`event` arrays from that, as `read_epos`
would. The analytic errors of every dataset are compared with the standard deviation of the
quantity across all datasets. With `N_REPEATS` datasets that standard deviation is itself
uncertain by about 1/sqrt(2 * N_REPEATS) = 3.5 %; the tolerance, `REL_TOL`, is about three
times that. The method's own spread across seeds was checked beforehand
(measurement script outside the repository): over 10 seeds the ratio had a
standard deviation of 0.025-0.038 and stayed within 0.92-1.08 for every quantity tested
here, while the binomial per-ion PME error gave 0.72-0.84.
The binomial per-ion error is checked to *fail* the same comparison, so the test does
discriminate.
"""

import numpy as np
import pytest

from lime_apt.analysis.multiplicity import (
    correct_multiplicity_for_efficiency,
    multiplicity_statistics,
    multiplicity_statistics_ranged_only,
)

N_REPEATS = 400
MEAN_EVENTS = 3000
REL_TOL = 0.12
TRUE_MULTIPLICITIES = np.array([1, 2, 3, 4, 6])
TRUE_PROBABILITIES = np.array([0.55, 0.28, 0.1, 0.05, 0.02])


def _dataset(rng, efficiency=1.0):
    """Per-ion `mult`/`event` of one simulated dataset; with `efficiency` < 1 every ion is
    detected with that probability, and events left without a detected ion vanish."""
    n_events = rng.poisson(MEAN_EVENTS)
    true_mult = rng.choice(TRUE_MULTIPLICITIES, size=n_events, p=TRUE_PROBABILITIES)
    observed = rng.binomial(true_mult, efficiency) if efficiency < 1 else true_mult
    observed = observed[observed > 0]
    mult = np.repeat(observed, observed)
    event = np.repeat(np.arange(observed.size), observed)
    return mult, event


def _assert_matches(analytic_errors, values, label):
    scatter = np.std(values, ddof=1)
    ratio = np.mean(analytic_errors) / scatter
    assert ratio == pytest.approx(1.0, abs=REL_TOL), f"{label}: analytic / scatter = {ratio:.3f}"


def test_pme_error_matches_the_scatter_over_datasets_and_the_binomial_one_does_not():
    rng = np.random.default_rng(1)
    pme, err, binomial = [], [], []
    for _ in range(N_REPEATS):
        stats = multiplicity_statistics(*_dataset(rng))
        pme.append(stats.pme)
        err.append(stats.pme_err)
        binomial.append(np.sqrt(stats.pme * (1 - stats.pme) / stats.n_ions))
    _assert_matches(err, pme, "PME")
    assert np.mean(binomial) / np.std(pme, ddof=1) < 1 - REL_TOL  # too small, by about 20 %


def test_ion_count_error_is_over_events_and_matches_the_scatter():
    rng = np.random.default_rng(2)
    counts = {m: [] for m in TRUE_MULTIPLICITIES}
    errors = {m: [] for m in TRUE_MULTIPLICITIES}
    for _ in range(N_REPEATS):
        stats = multiplicity_statistics(*_dataset(rng))
        # m * sqrt(events of multiplicity m), not sqrt(ions)
        assert np.allclose(stats.ion_counts_err, stats.multiplicities * np.sqrt(stats.event_counts))
        for m, count, err in zip(stats.multiplicities, stats.ion_counts, stats.ion_counts_err):
            counts[int(m)].append(count)
            errors[int(m)].append(err)
    for m in TRUE_MULTIPLICITIES:
        _assert_matches(errors[m], counts[m], f"ion count, m = {m}")


def test_pme_error_holds_when_only_some_ions_of_an_event_count():
    """`multiplicity_statistics_ranged_only`: the ions per event differ from the multiplicity."""
    rng = np.random.default_rng(3)
    pme, err = [], []
    for _ in range(N_REPEATS):
        mult, event = _dataset(rng)
        species_index = np.where(rng.random(mult.size) < 0.3, -1, 0)
        stats = multiplicity_statistics_ranged_only(mult, event, species_index)
        pme.append(stats.pme)
        err.append(stats.pme_err)
    _assert_matches(err, pme, "ranged-only PME")


def test_corrected_pme_statistical_error_matches_the_scatter_over_datasets():
    rng = np.random.default_rng(4)
    efficiency = 0.8
    n_max = int(TRUE_MULTIPLICITIES.max())
    pme, err = [], []
    for _ in range(N_REPEATS):
        stats = multiplicity_statistics(*_dataset(rng, efficiency))
        corrected = correct_multiplicity_for_efficiency(stats, efficiency, 0.0, n_max)
        pme.append(corrected.pme)
        err.append(corrected.pme_err_statistical)
        assert corrected.pme_err == corrected.pme_err_statistical
    _assert_matches(err, pme, "corrected PME")
    # Unbiased enough to be meaningful: the true PME of the simulated distribution.
    true_pme = np.sum((TRUE_MULTIPLICITIES * TRUE_PROBABILITIES)[1:]) / np.sum(
        TRUE_MULTIPLICITIES * TRUE_PROBABILITIES
    )
    assert np.mean(pme) == pytest.approx(true_pme, abs=3 * np.std(pme) / np.sqrt(N_REPEATS))
