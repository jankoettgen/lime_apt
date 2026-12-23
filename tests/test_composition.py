"""Tests for lime_apt.analysis.composition."""

import math

import numpy as np

from lime_apt.analysis.composition import (
    atomic_composition,
    mean_fragment_size,
    molecular_ion_fraction,
    species_distribution,
)


def test_mixed_assignment_with_unranged_and_ambiguous():
    # species 0: monatomic (n_atoms=1), species 1: molecular (n_atoms=2)
    n_atoms = np.array([1, 2])
    species_index = np.array([0, 0, 1, 1, 1, -1, -2, 0])
    # assigned (species_index >= 0): indices 0,1,2,3,4,7 -> 6 ions,
    # n_atoms per ion [1,1,2,2,2,1] -> 3 molecular, 3 monatomic
    event = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    result = molecular_ion_fraction(species_index, n_atoms, event=event)

    assert result.n_unranged == 1
    assert result.n_ambiguous == 1
    assert result.n_assigned == 6
    assert result.n_molecular == 3
    # Over events (assigned ions only): event 0 has 0 of 2 molecular, event 1 2 of 2,
    # event 2 1 of 1, event 3 0 of 1. Count error sqrt(0 + 4 + 1 + 0).
    assert math.isclose(result.n_molecular_err, math.sqrt(5))
    assert result.fraction == 0.5
    # Residuals Z_e - 0.5 N_e: -1, 1, 0.5, -0.5; sum of squares 2.5; Var = 4/3 * 2.5 / 6^2.
    # (Binomial over ions: sqrt(0.5 * 0.5 / 6) = 0.204 instead of 0.304.)
    assert math.isclose(result.fraction_err, math.sqrt(4 / 3 * 2.5 / 36))


def test_all_unranged():
    n_atoms = np.array([1, 2])
    species_index = np.full(5, -1)
    result = molecular_ion_fraction(species_index, n_atoms, event=np.arange(5))

    assert result.n_unranged == 5
    assert result.n_ambiguous == 0
    assert result.n_assigned == 0
    assert result.n_molecular == 0
    assert result.n_molecular_err == 0.0
    assert math.isnan(result.fraction)
    assert math.isnan(result.fraction_err)


def test_only_monatomic_species():
    n_atoms = np.array([1, 1, 1])
    species_index = np.array([0, 1, 2, 0, 1])
    result = molecular_ion_fraction(species_index, n_atoms, event=np.arange(5))

    assert result.n_unranged == 0
    assert result.n_ambiguous == 0
    assert result.n_assigned == 5
    assert result.n_molecular == 0
    assert result.n_molecular_err == 0.0
    assert result.fraction == 0.0
    assert result.fraction_err == 0.0


def test_mean_fragment_size_mixed_with_unranged_and_ambiguous():
    # species 0: 1 atom, species 1: 2 atoms, species 2: 3 atoms
    n_atoms = np.array([1, 2, 3])
    species_index = np.array([0, 0, 1, 1, 1, -1, -2, 2])
    # assigned (>= 0): indices 0,1,2,3,4,7 -> atom counts [1, 1, 2, 2, 2, 3]
    # sum = 11 over 6 ions -> mean 11/6
    event = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    result = mean_fragment_size(species_index, n_atoms, event=event)

    assert result.n_unranged == 1
    assert result.n_ambiguous == 1
    assert result.n_assigned == 6
    assert result.mean == 11 / 6
    assert result.distribution == {1: 2, 2: 3, 3: 1}
    assert sum(result.distribution.values()) == result.n_assigned

    # Over events: atoms / assigned ions per event are 2/2, 4/2, 2/1, 3/1; residuals
    # A_e - 11/6 N_e = -10/6, 2/6, 1/6, 7/6; sum of squares 154/36; Var = 4/3 * 154/36 / 6^2.
    assert math.isclose(result.mean_err, math.sqrt(4 / 3 * 154 / 36 / 36))


def test_mean_fragment_size_all_monatomic_has_zero_error():
    n_atoms = np.array([1, 1, 1])
    species_index = np.array([0, 1, 2, 0, 1])
    result = mean_fragment_size(species_index, n_atoms, event=np.arange(5))

    assert result.n_assigned == 5
    assert result.mean == 1.0
    assert result.mean_err == 0.0
    assert result.distribution == {1: 5}


def test_mean_fragment_size_simple_hand_computed_mean():
    # atoms per ion: [2, 3, 2, 3] -> sum 10 / 4 = 2.5
    n_atoms = np.array([2, 3])
    species_index = np.array([0, 1, 0, 1])
    result = mean_fragment_size(species_index, n_atoms, event=np.arange(4))

    assert result.mean == 2.5
    assert result.distribution == {2: 2, 3: 2}
    # Every ion its own event: the error over events is the ordinary standard error of the mean.
    assert math.isclose(result.mean_err, float(np.std([2, 3, 2, 3], ddof=1) / math.sqrt(4)))


def test_mean_fragment_size_all_unranged():
    n_atoms = np.array([1, 2])
    species_index = np.full(5, -1)
    result = mean_fragment_size(species_index, n_atoms, event=np.arange(5))

    assert result.n_unranged == 5
    assert result.n_ambiguous == 0
    assert result.n_assigned == 0
    assert math.isnan(result.mean)
    assert math.isnan(result.mean_err)
    assert result.distribution == {}


def test_mean_fragment_size_single_assigned_ion_has_nan_error():
    n_atoms = np.array([1, 1, 4])
    species_index = np.array([-1, 2, -2])
    result = mean_fragment_size(species_index, n_atoms, event=np.arange(3))

    assert result.n_unranged == 1
    assert result.n_ambiguous == 1
    assert result.n_assigned == 1
    assert result.mean == 4.0
    assert math.isnan(result.mean_err)
    assert result.distribution == {4: 1}


def test_species_distribution_mixed_with_unranged_and_ambiguous():
    # 3 species declared in the range file; species 2 has zero hits.
    species_index = np.array([0, 0, 1, 1, 1, -1, -2, 0])
    result = species_distribution(species_index, n_species=3)

    assert result.n_total == 8
    assert result.n_unranged == 1
    assert result.n_ambiguous == 1
    assert result.n_assigned == 6
    np.testing.assert_array_equal(result.ion_counts, [3, 3, 0])
    np.testing.assert_allclose(result.ion_fraction, [0.5, 0.5, 0.0])
    assert result.n_unranged_fraction == 1 / 8
    assert result.n_ambiguous_fraction == 1 / 8


def test_species_distribution_all_unranged_has_zero_fractions_not_nan():
    species_index = np.full(4, -1)
    result = species_distribution(species_index, n_species=2)

    assert result.n_assigned == 0
    np.testing.assert_array_equal(result.ion_counts, [0, 0])
    np.testing.assert_array_equal(result.ion_fraction, [0.0, 0.0])
    assert result.n_unranged == 4
    assert result.n_unranged_fraction == 1.0
    assert result.n_ambiguous_fraction == 0.0


def test_atomic_composition_mixed_monatomic_and_polyatomic():
    # species 0 = Fe (monatomic), species 1 = O (monatomic), species 2 = FeO
    # (polyatomic, one Fe and one O atom).
    species_composition = [(("Fe", 1),), (("O", 1),), (("Fe", 1), ("O", 1))]
    species_index = np.array([0, 0, 1, 2, -1, -2])
    # assigned ions (>= 0): two Fe, one O, one FeO -> 4 ions
    # atoms: Fe from species 0 (2*1) + species 2 (1*1) = 3
    #        O  from species 1 (1*1) + species 2 (1*1) = 2
    # total atoms = 5
    event = np.array([0, 0, 1, 2, 3, 3])
    result = atomic_composition(species_index, species_composition, event=event)

    assert result.n_assigned == 4
    assert result.n_atoms_total == 5
    assert result.element_names == ["Fe", "O"]
    np.testing.assert_array_equal(result.atom_counts, [3, 2])
    np.testing.assert_allclose(result.atom_fraction, [0.6, 0.4])
    # Over events: Fe atoms / all atoms per event 2/2 (two Fe ions), 0/1 (O), 1/2 (FeO);
    # residuals 2 - 1.2, 0 - 0.6, 1 - 1.2 -> sum of squares 1.04; Var = 3/2 * 1.04 / 5^2.
    # O is the complement and has the same error.
    expected = math.sqrt(1.5 * 1.04 / 25)
    np.testing.assert_allclose(result.atom_fraction_err, [expected, expected])


def test_atomic_composition_polyatomic_only_counts_every_atom():
    # single species "A2B": every assigned ion contributes 2 A atoms and 1 B atom.
    species_composition = [(("A", 2), ("B", 1))]
    species_index = np.array([0, 0, 0])
    result = atomic_composition(species_index, species_composition, event=np.arange(3))

    assert result.n_assigned == 3
    assert result.n_atoms_total == 9  # 3 ions * 3 atoms each
    assert result.element_names == ["A", "B"]
    np.testing.assert_array_equal(result.atom_counts, [6, 3])
    np.testing.assert_allclose(result.atom_fraction, [2 / 3, 1 / 3])


def test_atomic_composition_element_names_sorted_regardless_of_species_order():
    species_composition = [(("Zn", 1),), (("Al", 1),)]
    species_index = np.array([0, 1])
    result = atomic_composition(species_index, species_composition, event=np.arange(2))

    assert result.element_names == ["Al", "Zn"]
    np.testing.assert_array_equal(result.atom_counts, [1, 1])


def test_atomic_composition_all_unranged_has_zero_fractions_and_nan_error():
    species_composition = [(("Fe", 1),), (("O", 1),)]
    species_index = np.full(5, -1)
    result = atomic_composition(species_index, species_composition, event=np.arange(5))

    assert result.n_assigned == 0
    assert result.n_atoms_total == 0
    assert result.element_names == ["Fe", "O"]
    np.testing.assert_array_equal(result.atom_counts, [0, 0])
    np.testing.assert_array_equal(result.atom_fraction, [0.0, 0.0])
    assert all(math.isnan(e) for e in result.atom_fraction_err)


def test_species_distribution_empty_input_has_nan_total_fractions():
    species_index = np.array([], dtype=int)
    result = species_distribution(species_index, n_species=2)

    assert result.n_total == 0
    assert result.n_assigned == 0
    np.testing.assert_array_equal(result.ion_counts, [0, 0])
    assert math.isnan(result.n_unranged_fraction)
    assert math.isnan(result.n_ambiguous_fraction)
