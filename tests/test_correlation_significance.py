"""Tests for lime_apt.analysis.correlation.saxey_correlation_significance."""

import numpy as np
import pytest

from lime_apt.analysis.correlation import saxey_correlation_significance
from lime_apt.core.pairs import event_pairs


def test_significance_near_zero_with_no_real_correlation():
    # Both ions of every multiplicity-2 event are drawn independently and
    # uniformly, with no relationship between them or to the event index:
    # significance should scatter around 0 like a standard normal, not show
    # any systematic large excess anywhere.
    rng = np.random.default_rng(1)
    n_events = 20_000
    event = np.repeat(np.arange(n_events), [2] * n_events)
    m_n = rng.uniform(0, 100, n_events * 2)
    i = np.arange(0, n_events * 2, 2)
    j = i + 1

    result = saxey_correlation_significance(
        m_n, event, i, j, bin_width=5.0, mass_range=(0.0, 100.0), seed=0
    )

    valid = ~np.isnan(result.significance)
    assert valid.sum() == 400  # 20x20 bins, all populated with this much data
    assert np.nanmax(np.abs(result.significance)) < 6.0


def test_significance_large_with_injected_mass_correlation():
    # Every event's two masses sum to exactly 90: a strong, deterministic
    # pairing the random (uncorrelated) control cannot reproduce.
    rng = np.random.default_rng(2)
    n_events = 5_000
    event = np.repeat(np.arange(n_events), [2] * n_events)
    m1 = rng.uniform(0, 100, n_events)
    m2 = 90.0 - m1
    m_n = np.empty(n_events * 2)
    m_n[0::2], m_n[1::2] = m1, m2
    i = np.arange(0, n_events * 2, 2)
    j = i + 1

    result = saxey_correlation_significance(
        m_n, event, i, j, bin_width=5.0, mass_range=(0.0, 100.0), seed=0
    )

    assert np.nanmax(result.significance) > 10.0


def test_only_both_zero_bins_are_masked():
    rng = np.random.default_rng(3)
    n_events = 2_000
    event = np.repeat(np.arange(n_events), [2] * n_events)
    m_n = rng.uniform(0, 100, n_events * 2)
    i = np.arange(0, n_events * 2, 2)
    j = i + 1

    result = saxey_correlation_significance(
        m_n, event, i, j, bin_width=5.0, mass_range=(0.0, 100.0), seed=0
    )

    both_zero = (result.real_hist == 0) & (result.control_hist == 0)
    assert np.all(np.isnan(result.significance[both_zero]))
    assert np.all(~np.isnan(result.significance[~both_zero]))

    # a bin with real counts but zero control counts must still get a
    # finite (large) significance, not be dropped for lacking a minimum
    # control count -- there is deliberately no such threshold here.
    only_real = (result.real_hist > 0) & (result.control_hist == 0)
    if np.any(only_real):
        assert np.all(np.isfinite(result.significance[only_real]))


def test_significance_with_no_real_pairs_gives_an_empty_not_raising_result():
    """`i`/`j` empty (as `lime_apt.core.pairs.event_pairs` returns for a dataset with no
    multiplicity>1 events at all) must produce an all-NaN `significance` -- nothing to plot --
    not raise with a `ZeroDivisionError` from the real-to-control pair ratio (both 0 here)."""
    n_ions = 50
    m_n = np.linspace(1.0, 100.0, n_ions)
    event = np.arange(n_ions)
    i = np.empty(0, dtype=np.int32)
    j = np.empty(0, dtype=np.int32)

    result = saxey_correlation_significance(
        m_n, event, i, j, bin_width=5.0, mass_range=(0.0, 100.0), seed=0
    )

    assert result.real_hist.sum() == 0
    assert result.control_hist.sum() == 0
    assert np.all(np.isnan(result.significance))


def _signal_dataset(seed):
    """Doubles and triples with real structure: 15 % of doubles are an X-Y "molecule" pair
    (masses 10 and 20, an excess node), and no event holds two Al ions (13.5; a deficit node,
    as dead time produces at a common species' self-mass node). Ions sorted by mass within
    each event, as in real data."""
    rng = np.random.default_rng(seed)
    ipp = rng.choice([1, 2, 3], size=60_000, p=[0.6, 0.33, 0.07])
    mult = np.repeat(ipp, ipp)
    event = np.repeat(np.arange(ipp.size), ipp)
    mass = np.where(rng.random(mult.size) < 0.5, 13.5, 29.0)
    starts = np.flatnonzero(np.r_[True, event[1:] != event[:-1]])
    is_al = mass == 13.5
    # every Al after the first one of its event becomes Ni
    al_rank = np.cumsum(is_al) - np.repeat(np.r_[0, np.cumsum(is_al)[starts[1:] - 1]], ipp)
    first_al = is_al & (al_rank == 1)
    mass = np.where(is_al & ~first_al, 29.0, mass)
    molecule = (ipp == 2) & (rng.random(ipp.size) < 0.15)
    mol_starts = starts[molecule]
    mass[mol_starts], mass[mol_starts + 1] = 10.0, 20.0
    mass = mass + rng.normal(0, 0.05, mass.size)
    order = np.lexsort((mass, event))
    return mass[order], mult, event


def _node(result, m1, m2):
    centers = (result.edges[:-1] + result.edges[1:]) / 2
    p, q = np.argmin(np.abs(centers - m1)), np.argmin(np.abs(centers - m2))
    real = float(result.real_hist[p, q])
    expected = real - float(result.excess[p, q])
    scale = expected / float(result.control_hist[p, q])
    return float(result.significance[p, q]), real, expected, scale


@pytest.mark.parametrize("seed", [0, 1])
def test_significance_does_not_scale_with_the_number_of_mixes(seed):
    """More mixes only lower the control's own noise. Under the null-hypothesis variance
    E * (1 + scale), one and ten mixes differ by the control-noise factor
    sqrt((1 + scale_1) / (1 + scale_10)) ~ sqrt(2 / 1.1) and by the control's counting noise,
    nowhere near sqrt(10). With the observed real count in the variance, the deficit node
    (real count ~0, far below its expectation) grew by about sqrt(10) from one to ten mixes."""
    mass, mult, event = _signal_dataset(seed)
    i, j = event_pairs(mult, event)
    kwargs = {"bin_width": 0.5, "mass_range": (0.0, 40.0), "seed": seed}
    one = saxey_correlation_significance(mass, event, i, j, mixes=1, **kwargs)
    ten = saxey_correlation_significance(mass, event, i, j, mixes=10, **kwargs)

    for m1, m2 in ((13.5, 13.5), (10.0, 20.0), (13.5, 29.0)):
        sig_1, real, expected_1, scale_1 = _node(one, m1, m2)
        sig_10, _, _, scale_10 = _node(ten, m1, m2)
        # Standardized excess (R - E) / sqrt(E), free of the control-noise factor.
        z_1 = sig_1 * np.sqrt(1 + scale_1)
        z_10 = sig_10 * np.sqrt(1 + scale_10)
        # Control noise on z_1: E_1 has sd sqrt(E_1) (one mix), dz/dE ~ (R + E) / (2 E^1.5).
        tolerance = 4 * (real + expected_1) / (2 * expected_1) + 0.5
        assert abs(z_10 - z_1) < tolerance, ((m1, m2), sig_1, sig_10, z_1, z_10, tolerance)
        assert abs(sig_10) < 2 * abs(sig_1), ((m1, m2), sig_1, sig_10)
    assert _node(ten, 13.5, 13.5)[0] < -10  # the deficit node is actually a deficit
    assert _node(ten, 10.0, 20.0)[0] > 10  # the excess node is actually an excess


def test_bin_with_real_but_no_control_counts_is_finite():
    """Two doubles of disjoint masses, each other's only partner: the real pairs (5, 6) and
    (15, 16) never appear in the control, which only pairs across the two events. The
    control is floored at 1 in the variance term, so those bins are finite, not a division
    by zero; bins empty in both stay NaN."""
    event = np.array([0, 0, 1, 1])
    m_n = np.array([5.2, 6.2, 15.2, 16.2])
    i, j = np.array([0, 2]), np.array([1, 3])

    result = saxey_correlation_significance(
        m_n, event, i, j, bin_width=1.0, mass_range=(0.0, 20.0), mixes=3, seed=0
    )

    only_real = (result.real_hist > 0) & (result.control_hist == 0)
    assert only_real.sum() == 4  # (5, 6), (15, 16) and their mirrored bins
    assert np.all(np.isfinite(result.significance[only_real]))
    assert np.all(result.significance[only_real] > 0)
    both_zero = (result.real_hist == 0) & (result.control_hist == 0)
    assert np.all(np.isnan(result.significance[both_zero]))
