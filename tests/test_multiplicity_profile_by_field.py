"""Tests for lime_apt.analysis.multiplicity.multiplicity_profile_by_field."""

import numpy as np
import pytest

from lime_apt.analysis.multiplicity import multiplicity_profile_by_field

# 10 ions, field = 0..9; only ions at field 4, 5, 6 are multi-hit (mult=2).
# Splitting at the midpoint (4.5 or 5) always separates indices 0-4 from
# 5-9: bin0 (field 0-4) contains one multi ion (field=4) out of 5 -> 0.2;
# bin1 (field 5-9) contains two multi ions (field=5, 6) out of 5 -> 0.4.
_FIELD = np.arange(10, dtype=float)
_MULT = np.array([1, 1, 1, 1, 2, 2, 2, 1, 1, 1])
# Ions 4 and 5 are one event (which the midpoint split puts into different bins); ion 6's
# partner is not in the data. Every other ion is its own event.
_EVENT = np.array([0, 1, 2, 3, 4, 4, 5, 6, 7, 8])


# Both splits give every bin five one-ion contributions (event 4 contributes one ion to each
# bin): bin0 residuals 4 x -0.2 and 0.8, sum of squares 0.8, Var = 5/4 * 0.8 / 25 = 0.04;
# bin1 2 x 0.6 and 3 x -0.4, sum 1.2, Var = 5/4 * 1.2 / 25 = 0.06.
_SPLIT_ERR = [0.2, np.sqrt(0.06)]


def test_n_bins_matches_hand_computation():
    result = multiplicity_profile_by_field(_FIELD, _MULT, n_bins=2, event=_EVENT)

    assert list(result.edges) == [0.0, 4.5, 9.0]
    assert list(result.n_ions) == [5, 5]
    assert list(result.fraction) == [0.2, 0.4]
    assert np.allclose(result.fraction_err, _SPLIT_ERR)


def test_bin_width_matches_hand_computation():
    # bin_width=5 over [0, 9] -> ceil(9/5)=2 bins, edges [0, 5, 10] --
    # same index split (0-4 / 5-9) as the n_bins=2 case above, so the same
    # fractions, just different (wider, round-numbered) edges.
    result = multiplicity_profile_by_field(_FIELD, _MULT, bin_width=5.0, event=_EVENT)

    assert list(result.edges) == [0.0, 5.0, 10.0]
    assert list(result.n_ions) == [5, 5]
    assert list(result.fraction) == [0.2, 0.4]
    assert np.allclose(result.fraction_err, _SPLIT_ERR)


def test_bin_width_computes_more_bins_than_data_span_needs():
    # bin_width=3 over [0, 9] -> exactly 3 bins, edges [0, 3, 6, 9].
    # bin0: field 0,1,2 -> mult 1,1,1 -> 0/3
    # bin1: field 3,4,5 -> mult 1,2,2 -> 2/3
    # bin2: field 6,7,8,9 -> mult 2,1,1,1 -> 1/4
    result = multiplicity_profile_by_field(_FIELD, _MULT, bin_width=3.0, event=_EVENT)

    assert list(result.edges) == [0.0, 3.0, 6.0, 9.0]
    assert list(result.n_ions) == [3, 3, 4]
    assert np.allclose(result.fraction, [0.0, 2 / 3, 0.25])
    # Over events. bin0: three events without a multi-hit ion -> 0. bin1: event 3 (0 of 1)
    # and both ions of event 4 (2 of 2): residuals -2/3, 2 - 4/3 -> Var = 2 * (8/9) / 3^2,
    # error 4/9 (binomial over ions: 0.27). bin2: four one-ion events, one multi-hit:
    # Var = 4/3 * 0.75 / 4^2 -> 0.25.
    assert np.allclose(result.fraction_err, [0.0, 4 / 9, 0.25])


def test_all_single_hit_gives_zero_pme_and_zero_error():
    field = np.array([0.0, 1.0, 2.0, 3.0])
    mult = np.ones(4, dtype=int)

    result = multiplicity_profile_by_field(field, mult, n_bins=1, event=np.arange(4))

    assert result.n_ions.tolist() == [4]
    assert result.fraction.tolist() == [0.0]
    # p=0 gives zero variance exactly.
    assert result.fraction_err.tolist() == [0.0]


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="length"):
        multiplicity_profile_by_field(np.array([1.0, 2.0]), np.array([1]), n_bins=2, event=np.arange(2))


def test_requires_exactly_one_of_n_bins_or_bin_width():
    with pytest.raises(ValueError, match="exactly one"):
        multiplicity_profile_by_field(_FIELD, _MULT, event=_EVENT)
    with pytest.raises(ValueError, match="exactly one"):
        multiplicity_profile_by_field(_FIELD, _MULT, n_bins=2, bin_width=1.0, event=_EVENT)
