"""Tests for lime_apt.analysis.spectrum."""

import math

import numpy as np
import pytest

from lime_apt.analysis.spectrum import mass_spectrum, pulse_statistics


def test_mass_spectrum_occupied_bins_match_hand_computation():
    # bin_width=5, mass_range=(0,25) -> edges [0,5,10,15,20,25]
    # 10.5,10.6 -> bin2 [10,15); 15.2 -> bin3 [15,20); 20.9,20.95,20.99 -> bin4 [20,25)
    m_n = np.array([10.5, 10.6, 15.2, 20.9, 20.95, 20.99])

    result = mass_spectrum(m_n, bin_width=5, mass_range=(0.0, 25.0))

    assert list(result.edges) == [0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    assert list(result.counts) == [0, 0, 2, 1, 3]
    assert list(result.counts_err) == [0, 0, math.sqrt(2), 1, math.sqrt(3)]


def test_mass_spectrum_multiplicity_filter():
    m_n = np.array([10.5, 10.6, 15.2, 20.9, 20.95, 20.99])
    mult = np.array([1, 1, 2, 2, 3, 3])

    # only the two mult=2 ions (15.2, 20.9) survive
    result = mass_spectrum(m_n, bin_width=5, mass_range=(0.0, 25.0), mult=mult, min_mult=2, max_mult=2)

    assert list(result.counts) == [0, 0, 0, 1, 1]
    assert result.counts.sum() == 2


def test_mass_spectrum_filter_without_mult_raises():
    m_n = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="mult"):
        mass_spectrum(m_n, bin_width=1, mass_range=(0.0, 5.0), min_mult=2)


def test_pulse_statistics_matches_hand_computation():
    # 4 events, pulse gaps 5, 3, 10, 2 -> total 20 pulses over 7 ions
    pslep = np.array([5, 3, 0, 10, 2, 0, 0])
    mult = np.array([1, 2, 2, 1, 3, 3, 3])
    event = np.array([0, 1, 1, 2, 3, 3, 3])

    result = pulse_statistics(pslep, mult, event)

    assert list(result.pulse_gaps) == [5, 3, 10, 2]
    assert result.n_events == 4
    assert result.n_ions == 7
    assert result.total_pulses == 20
    assert result.mean_ions_per_pulse == 7 / 20


def test_pulse_statistics_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="length"):
        pulse_statistics(np.array([1, 0]), np.array([1]), np.array([0, 0]))
