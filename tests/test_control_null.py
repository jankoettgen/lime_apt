"""Null test for the event-mixing control of the Saxey significance and the detector pair
correlation g(r).

A synthetic dataset without any correlation by construction, but with the structure that
matters: every ion is drawn independently, the species mix depends on the event's multiplicity
(doubles 60 % Al / 40 % Ni, larger events 40/60), the detector position depends on the species
(Al slightly broader), and the ions of each event are sorted by mass, as time of flight sorts
them in real data. A correct control finds nothing here: the Saxey significance behaves like
standard normal noise, and g(r) = 1 within its error bars.

The earlier controls fail this test (measured on the full-size version in
docs/user_guide.md#saxey-normalized): event mixing that kept the real pair's positions k/l copies the
mass sorting into the control (Saxey significance up to +-99 sigma at the self-mass nodes), and
the earlier Saxey control -- random multi-hit ions regardless of multiplicity -- mixes the
spectra of doubles and larger events (up to ~10 sigma).
"""

import numpy as np
import pytest

from lime_apt.analysis.correlation import (
    saxey_correlation_significance,
    saxey_histogram,
)
from lime_apt.analysis.detector import pair_correlation
from lime_apt.core.pairs import CONTROL_MIXES, event_mixing_control_pairs, event_pairs

N_EVENTS = 100_000
MASS_RANGE = (0.0, 40.0)
BIN_WIDTH = 0.5
MIN_COUNTS = 30  # pixels/bins with at least this many real counts are judged


def _null_dataset(seed):
    """Per-ion mass, detector x/y, multiplicity and event index; see the module docstring."""
    rng = np.random.default_rng(seed)
    ipp = rng.choice([1, 2, 3, 4], size=N_EVENTS, p=[0.80, 0.17, 0.028, 0.002])
    mult = np.repeat(ipp, ipp)
    event = np.repeat(np.arange(ipp.size), ipp)
    n = mult.size
    is_al = rng.random(n) < np.where(mult >= 3, 0.4, 0.6)
    al = np.where(rng.random(n) < 0.9, 13.5, 27.0)  # mostly Al2+, some Al+
    ni = rng.choice([58, 60, 62], size=n, p=[0.70, 0.26, 0.04]) / 2.0  # Ni2+ isotopes
    mass = np.where(is_al, al, ni) + rng.normal(0, 0.05, n)
    sigma = np.where(is_al, 12.0, 10.0)
    det_x = rng.normal(0, 1, n) * sigma
    det_y = rng.normal(0, 1, n) * sigma
    order = np.lexsort((mass, event))  # time-of-flight order within each event
    return mass[order], det_x[order], det_y[order], mult, event


def _assert_noise(significance, real_counts, label):
    """Pixels with enough counts must look like N(0, 1) noise."""
    judged = significance[(real_counts >= MIN_COUNTS) & np.isfinite(significance)]
    assert judged.size >= 50, label
    mean, sd = judged.mean(), judged.std()
    share_large = np.mean(np.abs(judged) > 3)
    assert abs(mean) < 0.35, (label, mean)
    assert 0.6 < sd < 1.4, (label, sd)
    assert share_large < 0.03, (label, share_large)  # expected ~0.3 %; 2 of ~85 pixels still pass


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_saxey_significance_is_noise_under_the_null(seed):
    mass, _, _, mult, event = _null_dataset(seed)
    i, j = event_pairs(mult, event)

    result = saxey_correlation_significance(
        mass, event, i, j, bin_width=BIN_WIDTH, mass_range=MASS_RANGE, seed=seed
    )

    _assert_noise(result.significance, result.real_hist, f"seed {seed}")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_event_mixing_control_matches_the_real_mass_pairs_under_the_null(seed):
    """The control pairs themselves, checked on the quantity most sensitive to the mass
    sorting within events: their Saxey histogram must match the real pairs' up to noise."""
    mass, _, _, mult, event = _null_dataset(seed)
    i, j = event_pairs(mult, event)
    rng = np.random.default_rng(seed)

    control = None
    n_control = 0
    for _ in range(CONTROL_MIXES):
        a, b, used, _ = event_mixing_control_pairs(event, i, j, 100, rng)
        counts = saxey_histogram(mass, a, b, bin_width=BIN_WIDTH, mass_range=MASS_RANGE).counts
        control = counts.astype(float) if control is None else control + counts
        n_control += a.size
    real = saxey_histogram(mass, i[used], j[used], bin_width=BIN_WIDTH, mass_range=MASS_RANGE).counts
    real = real.astype(float)
    scale = used.sum() / n_control
    # Variance under the null hypothesis, as in saxey_correlation_significance.
    variance = scale * (1 + scale) * np.maximum(control, 1)
    significance = np.full(real.shape, np.nan)
    ok = (real > 0) | (control > 0)
    significance[ok] = (real - scale * control)[ok] / np.sqrt(variance[ok])

    _assert_noise(significance, real, f"seed {seed}")


@pytest.mark.parametrize("seed", [0, 1])
def test_pair_correlation_is_one_under_the_null(seed):
    _, det_x, det_y, mult, event = _null_dataset(seed)
    i, j = event_pairs(mult, event)

    result = pair_correlation(det_x, det_y, event, i, j, bins=np.arange(0.0, 60.0, 0.5), seed=seed)

    judged = (result.real_hist >= MIN_COUNTS) & np.isfinite(result.g)
    z = (result.g[judged] - 1) / result.g_err[judged]
    assert judged.sum() >= 50
    assert np.median(np.abs(z)) < 1.0, np.median(np.abs(z))
    assert np.mean(np.abs(z) > 3) < 0.03
