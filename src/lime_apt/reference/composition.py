"""Reference: composition of the ranged ions.

Tab "Composition". Fast version: `lime_apt.analysis.composition`: `species_distribution`,
`molecular_ion_fraction`, `mean_fragment_size` and `atomic_composition`.
Method: docs/user_guide.md#composition-pmi (PMI) and docs/user_guide.md#statistics-local (errors over events).

`species_index` is the species number per ion (`lime_apt.reference.ranging`): negative for an ion
that is unranged (-1) or in ranges of different species (-2). Only ranged ions count below.
"""

import numpy as np

from lime_apt.reference.event_errors import ratio_over_events


def species_distribution(species_index, n_species):
    """How many ions each species has, and its share of the ranged ions."""
    ranged = species_index >= 0
    ion_counts = np.bincount(species_index[ranged], minlength=n_species)
    n_assigned = np.count_nonzero(ranged)
    return {
        "ion_counts": ion_counts,
        "ion_fraction": ion_counts / n_assigned if n_assigned else np.zeros(n_species),
        "n_assigned": n_assigned,
        "n_unranged": np.count_nonzero(species_index == -1),
        "n_ambiguous": np.count_nonzero(species_index == -2),
        "n_total": species_index.size,
    }


def molecular_ion_fraction(species_index, n_atoms, event):
    """PMI = ranged ions of a species with more than one atom / ranged ions        (methods 3.2)

    `n_atoms[s]` is the number of atoms of species s. The error is taken over events; that of the
    count of molecular ions is sqrt(sum over events of (molecular ions of the event)**2).
    """
    ranged = species_index >= 0
    is_molecular = n_atoms[species_index[ranged]] > 1
    fraction, fraction_err = ratio_over_events(event[ranged], is_molecular)
    molecular_ions_of_event = np.bincount(event[ranged], weights=is_molecular)
    return {
        "fraction": fraction[0],
        "fraction_err": fraction_err[0],
        "n_molecular": np.count_nonzero(is_molecular),
        "n_molecular_err": np.sqrt(np.sum(molecular_ions_of_event**2)),
        "n_assigned": np.count_nonzero(ranged),
    }


def mean_fragment_size(species_index, n_atoms, event):
    """Mean number of atoms per ranged ion = atoms in ranged ions / ranged ions; error over events."""
    ranged = species_index >= 0
    atoms_of_ion = n_atoms[species_index[ranged]]
    mean, mean_err = ratio_over_events(event[ranged], atoms_of_ion)
    sizes, ions_of_size = np.unique(atoms_of_ion, return_counts=True)
    return {
        "mean": mean[0],
        "mean_err": mean_err[0],
        "n_assigned": np.count_nonzero(ranged),
        "distribution": dict(zip(sizes.tolist(), ions_of_size.tolist(), strict=True)),
    }


def atomic_composition(species_index, species_composition, event):
    """Share of each element among the atoms of the ranged ions.

    `species_composition[s]` lists `(element, count)` for species s: an ion Sb2Te+ adds two Sb
    atoms and one Te atom. For element k:

        fraction_k = atoms of k in ranged ions / all atoms in ranged ions

    a ratio of two sums over ions, so its error is the one over events (methods 4.5).
    """
    element_names = sorted({element for composition in species_composition for element, _ in composition})
    atoms_of_element = np.zeros((len(species_composition), len(element_names)))  # [species, element]
    for species, composition in enumerate(species_composition):
        for element, count in composition:
            atoms_of_element[species, element_names.index(element)] += count
    atoms_in_species = atoms_of_element.sum(axis=1)

    ranged = species_index >= 0
    ion_species = species_index[ranged]
    atom_counts = atoms_of_element[ion_species].sum(axis=0)
    atom_fraction_err = [
        ratio_over_events(event[ranged], atoms_of_element[ion_species, k], atoms_in_species[ion_species])[1][0]
        for k in range(len(element_names))
    ]
    return {
        "element_names": element_names,
        "atom_counts": atom_counts,
        "atom_fraction": atom_counts / atom_counts.sum(),
        "atom_fraction_err": np.array(atom_fraction_err),
        "n_assigned": np.count_nonzero(ranged),
        "n_atoms_total": atom_counts.sum(),
    }
