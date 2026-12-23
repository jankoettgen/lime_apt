"""Tests for lime_apt.analysis.multiplicity.correct_multiplicity_for_efficiency.

Each test builds a *true* event multiplicity distribution, forward-computes
the expected *observed* distribution under a known detection efficiency
(the same binomial thinning `correct_multiplicity_for_efficiency` inverts),
and checks that the correction recovers the original true distribution.
Because the forward step uses the distribution's expectation directly
(matrix-vector product), rather than sampling individual ions, the
round-trip is exact up to floating point error — there is no statistical
noise to average over.
"""

import math

import numpy as np
import pytest

from lime_apt.analysis.multiplicity import (
    MultiplicityStatistics,
    correct_multiplicity_for_efficiency,
)


def _observed_stats(multiplicities, event_counts) -> MultiplicityStatistics:
    """Build a MultiplicityStatistics stub with only the fields the correction reads."""
    multiplicities = np.asarray(multiplicities)
    event_counts = np.asarray(event_counts, dtype=float)
    return MultiplicityStatistics(
        multiplicities=multiplicities,
        n_ions=0,
        n_events=int(event_counts.sum()),
        ion_counts=np.zeros_like(event_counts),
        ion_counts_err=np.zeros_like(event_counts),
        ion_fraction=np.zeros_like(event_counts),
        event_counts=event_counts,
        event_counts_err=np.sqrt(event_counts),
        event_fraction=event_counts / event_counts.sum(),
        pme=0.0,
        pme_err=0.0,
    )


def _forward_thin(true_event_counts: np.ndarray, efficiency: float) -> np.ndarray:
    """Expected observed event counts under binomial thinning of true_event_counts."""
    n_max = true_event_counts.size
    n_values = np.arange(1, n_max + 1)
    observed = np.zeros(n_max)
    for n, count in zip(n_values, true_event_counts):
        for k in range(1, n + 1):
            observed[k - 1] += count * math.comb(n, k) * efficiency**k * (1 - efficiency) ** (n - k)
    return observed


def test_recovers_true_distribution_leap5000():
    true_event_counts = np.array([1000.0, 400.0, 150.0, 40.0, 10.0])
    efficiency = 0.80  # LEAP 5000 XS, CONTRIBUTING.md, "Code conventions"

    observed = _forward_thin(true_event_counts, efficiency)
    stats = _observed_stats(np.arange(1, 6), observed)

    result = correct_multiplicity_for_efficiency(stats, efficiency)

    assert list(result.multiplicities) == [1, 2, 3, 4, 5]
    np.testing.assert_allclose(result.event_counts, true_event_counts, atol=1e-6)


def test_recovers_true_distribution_leap4000():
    true_event_counts = np.array([500.0, 300.0, 120.0, 30.0])
    efficiency = 0.55  # LEAP 4000 X Si, CONTRIBUTING.md, "Code conventions"

    observed = _forward_thin(true_event_counts, efficiency)
    stats = _observed_stats(np.arange(1, 5), observed)

    result = correct_multiplicity_for_efficiency(stats, efficiency)

    np.testing.assert_allclose(result.event_counts, true_event_counts, atol=1e-6)


def test_perfect_efficiency_is_identity():
    true_event_counts = np.array([200.0, 80.0, 20.0])
    stats = _observed_stats(np.arange(1, 4), true_event_counts)

    result = correct_multiplicity_for_efficiency(stats, efficiency=1.0)

    np.testing.assert_allclose(result.event_counts, true_event_counts, atol=1e-9)


def test_corrected_pme_matches_hand_computed_true_distribution():
    # 2 true events of multiplicity 1, 1 of multiplicity 3:
    # true ions = 2*1 + 1*3 = 5, multi ions = 1*3 = 3, PME = 3/5 = 0.6
    true_event_counts = np.array([2.0, 0.0, 1.0])
    efficiency = 0.7

    observed = _forward_thin(true_event_counts, efficiency)
    stats = _observed_stats(np.arange(1, 4), observed)

    result = correct_multiplicity_for_efficiency(stats, efficiency)

    np.testing.assert_allclose(result.event_counts, true_event_counts, atol=1e-6)
    assert result.pme == pytest.approx(0.6, abs=1e-6)


def test_efficiency_err_propagates_into_pme_err():
    true_event_counts = np.array([1000.0, 400.0, 150.0, 40.0])
    efficiency = 0.80

    observed = _forward_thin(true_event_counts, efficiency)
    stats = _observed_stats(np.arange(1, 5), observed)

    result = correct_multiplicity_for_efficiency(
        stats, efficiency, efficiency_err=0.05
    )

    assert result.pme_err_efficiency > 0.0
    assert result.pme_err == pytest.approx(math.hypot(result.pme_err_efficiency, result.pme_err_statistical))
    assert result.efficiency == efficiency
    assert result.efficiency_err == 0.05

    no_err_result = correct_multiplicity_for_efficiency(stats, efficiency)
    # Without an efficiency uncertainty only the statistical part is left, and it does not
    # depend on efficiency_err.
    assert no_err_result.pme_err_efficiency == 0.0
    assert no_err_result.pme_err == no_err_result.pme_err_statistical > 0.0
    assert no_err_result.pme_err_statistical == pytest.approx(result.pme_err_statistical)
    assert no_err_result.pme == pytest.approx(result.pme, abs=1e-9)


def test_n_max_extends_beyond_observed_range():
    true_event_counts = np.array([200.0, 80.0, 20.0])
    stats = _observed_stats(np.arange(1, 4), true_event_counts)

    result = correct_multiplicity_for_efficiency(stats, efficiency=1.0, n_max=5)

    assert list(result.multiplicities) == [1, 2, 3, 4, 5]
    np.testing.assert_allclose(result.event_counts[:3], true_event_counts, atol=1e-9)
    np.testing.assert_allclose(result.event_counts[3:], [0.0, 0.0], atol=1e-9)


def test_n_max_below_observed_range_rejected():
    stats = _observed_stats([1, 2, 3], [10.0, 5.0, 1.0])

    with pytest.raises(ValueError, match="n_max"):
        correct_multiplicity_for_efficiency(stats, efficiency=0.8, n_max=2)


def test_efficiency_out_of_range_rejected():
    stats = _observed_stats([1, 2], [10.0, 5.0])

    with pytest.raises(ValueError, match="efficiency"):
        correct_multiplicity_for_efficiency(stats, efficiency=0.0)
    with pytest.raises(ValueError, match="efficiency"):
        correct_multiplicity_for_efficiency(stats, efficiency=1.5)


def _stats(observed):
    return _observed_stats(np.arange(1, observed.size + 1), observed)


def test_event_counts_err_hand_computed_for_two_multiplicities():
    """n_max = 2: T2 = N2 / eps^2 and T1 = N1 / eps - 2 (1 - eps) N2 / eps^2, so with independent
    Poisson counts var T2 = N2 / eps^4 and var T1 = N1 / eps^2 + 4 (1 - eps)^2 N2 / eps^4."""
    efficiency = 0.8
    n1, n2 = 900.0, 160.0
    corrected = correct_multiplicity_for_efficiency(_stats(np.array([n1, n2])), efficiency)
    assert corrected.event_counts == pytest.approx([n1 / efficiency - 2 * 0.2 * n2 / efficiency**2, n2 / efficiency**2])
    expected = [
        math.sqrt(n1 / efficiency**2 + 4 * 0.2**2 * n2 / efficiency**4),
        math.sqrt(n2 / efficiency**4),
    ]
    assert corrected.event_counts_err == pytest.approx(expected)


def test_event_counts_err_is_poisson_at_perfect_efficiency():
    observed = np.array([400.0, 100.0, 25.0])
    corrected = correct_multiplicity_for_efficiency(_stats(observed), 1.0)
    assert corrected.event_counts_err == pytest.approx(np.sqrt(observed))


def test_event_counts_err_matches_the_spread_of_redrawn_observed_counts():
    """The propagated error against a direct simulation: observed counts redrawn 4000 times
    (Poisson) and corrected each time. The spread of a standard deviation estimated from 4000
    draws is 1 / sqrt(2 * 4000) = 1.1 %; 5 % leaves room for that."""
    efficiency = 0.8
    observed = _forward_thin(np.array([50000.0, 20000.0, 9000.0, 4000.0, 2000.0, 1000.0]), efficiency)
    corrected = correct_multiplicity_for_efficiency(_stats(observed), efficiency)
    rng = np.random.default_rng(7)
    draws = np.array(
        [
            correct_multiplicity_for_efficiency(_stats(rng.poisson(observed).astype(float)), efficiency).event_counts
            for _ in range(4000)
        ]
    )
    assert corrected.event_counts_err == pytest.approx(draws.std(axis=0, ddof=1), rel=0.05)
    # Larger than sqrt(count), as if the corrected count had been counted: at the top
    # T = N / eps^n and its error sqrt(N) / eps^n = sqrt(T) / eps^(n/2), here n = 6.
    assert corrected.event_counts_err[-1] == pytest.approx(math.sqrt(corrected.event_counts[-1]) / efficiency**3)


def test_event_counts_err_with_n_max_beyond_the_observed_range():
    observed = np.array([400.0, 100.0, 25.0])
    corrected = correct_multiplicity_for_efficiency(_stats(observed), 0.8, n_max=5)
    assert corrected.event_counts_err.shape == (5,)
    assert np.all(corrected.event_counts_err[3:] == 0)  # nothing observed there, nothing above
    shorter = correct_multiplicity_for_efficiency(_stats(observed), 0.8)
    assert corrected.event_counts_err[:3] == pytest.approx(shorter.event_counts_err)
