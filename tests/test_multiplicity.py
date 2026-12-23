"""Tests for lime_apt.analysis.multiplicity, against tests/synthetic.py."""

import math

import numpy as np
from synthetic import make_epos_file

from lime_apt.analysis.multiplicity import multiplicity_statistics
from lime_apt.io.epos import read_epos

# Ion-level multiplicity sequence for this input is, by hand:
# np.repeat([1,1,2,3,1,2], [1,1,2,3,1,2]) == [1,1,2,2,3,3,3,1,2,2]
# giving 3 ions of mult 1, 4 of mult 2, 3 of mult 3 (10 ions total), and
# 3 events of mult 1, 2 of mult 2, 1 of mult 3 (6 events total).
MULTIPLICITIES = [1, 1, 2, 3, 1, 2]
SEED = 0


def _read(tmp_path):
    path = tmp_path / "synthetic.epos"
    make_epos_file(path, MULTIPLICITIES, seed=SEED)
    return read_epos(path)


def test_ion_based_distribution(tmp_path):
    data = _read(tmp_path)
    stats = multiplicity_statistics(data.mult, data.event)

    assert list(stats.multiplicities) == [1, 2, 3]
    assert stats.n_ions == 10
    assert list(stats.ion_counts) == [3, 4, 3]
    assert list(stats.ion_fraction) == [0.3, 0.4, 0.3]
    # Over events, not ions: m * sqrt(events of multiplicity m) = 1*sqrt(3), 2*sqrt(2), 3*sqrt(1).
    assert np.allclose(stats.ion_counts_err, [math.sqrt(3), 2 * math.sqrt(2), 3.0])


def test_event_based_distribution(tmp_path):
    data = _read(tmp_path)
    stats = multiplicity_statistics(data.mult, data.event)

    assert stats.n_events == 6
    assert list(stats.event_counts) == [3, 2, 1]
    assert list(stats.event_fraction) == [0.5, 1 / 3, 1 / 6]
    assert list(stats.event_counts_err) == [
        math.sqrt(3),
        math.sqrt(2),
        math.sqrt(1),
    ]


def test_pme_and_error(tmp_path):
    data = _read(tmp_path)
    stats = multiplicity_statistics(data.mult, data.event)

    # 3 of the 10 ions have multiplicity 1, so 10 - 3 = 7 come from
    # multiple events (multiplicity > 1): PME = 7/10 = 0.7
    assert stats.pme == 0.7
    # Ratio estimator over the 6 events (ions in multi-hit events M_e, all ions A_e):
    # residuals M_e - 0.7 A_e are -0.7 (3 singles), 2 - 1.4 = 0.6 (2 doubles), 3 - 2.1 = 0.9
    # (the triple); sum of squares 1.47 + 0.72 + 0.81 = 3.0;
    # Var = 6/5 * 3.0 / 10^2 = 0.036. (Binomial over ions would give sqrt(0.021) = 0.145.)
    assert math.isclose(stats.pme_err, math.sqrt(0.036))


def test_matches_manual_repeat(tmp_path):
    data = _read(tmp_path)
    expected_mult = np.repeat(MULTIPLICITIES, MULTIPLICITIES)
    assert np.array_equal(data.mult, expected_mult)

    stats = multiplicity_statistics(data.mult, data.event)
    assert stats.ion_counts.sum() == stats.n_ions
    assert stats.event_counts.sum() == stats.n_events
