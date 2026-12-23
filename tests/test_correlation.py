"""Tests for lime_apt.analysis.correlation."""

import numpy as np

from lime_apt.analysis.correlation import saxey_histogram


def test_occupied_bins_match_hand_computation():
    # bin_width=1.0, mass_range=(0,10) -> 10 bins, edges 0..10, bin index
    # equals floor(value) for these masses.
    # pair (1.5, 3.5) -> bin (1, 3) and its symmetric counterpart (3, 1)
    # pair (7.2, 9.9) -> bin (7, 9) and its symmetric counterpart (9, 7)
    m_n = np.array([1.5, 3.5, 7.2, 9.9])
    i = np.array([0, 2])
    j = np.array([1, 3])

    result = saxey_histogram(m_n, i, j, bin_width=1.0, mass_range=(0.0, 10.0))

    assert list(result.edges) == list(range(11))
    assert result.counts.shape == (10, 10)
    assert result.counts.sum() == 4

    expected_nonzero = {(1, 3), (3, 1), (7, 9), (9, 7)}
    actual_nonzero = set(zip(*np.nonzero(result.counts)))
    assert actual_nonzero == expected_nonzero
    for a, b in expected_nonzero:
        assert result.counts[a, b] == 1


def test_default_bin_width_and_range():
    m_n = np.array([0.0, 0.05, 499.95, 500.0])
    i = np.array([0])
    j = np.array([2])  # (0.05, 499.95)

    result = saxey_histogram(m_n, i, j)

    assert result.edges[0] == 0.0
    assert result.edges[-1] == 500.0
    assert result.edges.size == 5001  # 5000 bins of 0.1 Da from 0 to 500
    assert result.counts.shape == (5000, 5000)
    assert result.counts.sum() == 2  # symmetrized: (0.05,499.95) and (499.95,0.05)


def test_default_dtype_is_float32():
    m_n = np.array([1.5, 3.5])
    i = np.array([0])
    j = np.array([1])

    result = saxey_histogram(m_n, i, j, bin_width=1.0, mass_range=(0.0, 10.0))

    assert result.counts.dtype == np.float32


def test_dtype_parameter_overrides_default():
    m_n = np.array([1.5, 3.5])
    i = np.array([0])
    j = np.array([1])

    result = saxey_histogram(m_n, i, j, bin_width=1.0, mass_range=(0.0, 10.0), dtype=np.float64)

    assert result.counts.dtype == np.float64


def test_default_range_histogram_memory_size():
    # 0-500 Da at 0.1 Da bins is a 5000x5000 histogram; at float32 (default)
    # that's 100 MB, half of what float64 would take.
    m_n = np.array([1.5, 3.5])
    i = np.array([0])
    j = np.array([1])

    result = saxey_histogram(m_n, i, j)

    assert result.counts.shape == (5000, 5000)
    assert result.counts.nbytes == 5000 * 5000 * 4
    assert result.counts.nbytes == 100_000_000


def test_symmetric_about_the_diagonal():
    rng = np.random.default_rng(0)
    m_n = rng.uniform(0, 200, 500)
    i = rng.integers(0, 500, 300)
    j = rng.integers(0, 500, 300)

    result = saxey_histogram(m_n, i, j, bin_width=1.0, mass_range=(0.0, 200.0))

    assert np.array_equal(result.counts, result.counts.T)
    assert result.counts.sum() == 600  # every pair contributes two entries
