"""Several quantities of a proxigram in one pass (issue #148, `lime_apt.analysis.proxigram_quantities`
and `isosurface.feature_quantity_proxigrams`): the local PME and ion concentrations bit for bit as the
single-quantity functions give them, the atomic composition per bin as the Composition tab computes it
for the ions of that bin, and a known decomposition of molecular ions recovered within its error."""

from __future__ import annotations

import numpy as np
import pytest
import synthetic_isosurface as synth

from lime_apt.analysis import isosurface as iso
from lime_apt.analysis.composition import atomic_composition
from lime_apt.analysis.cylinder import (
    Cylinder,
    concentration_cylinder_profile,
    multiplicity_cylinder_profile,
)
from lime_apt.analysis.interface import (
    Plane,
    concentration_proxigram,
    signed_distance_to_plane,
)
from lime_apt.analysis.multiplicity import multiplicity_counts, multiplicity_proxigram
from lime_apt.analysis.proxigram_quantities import (
    ELEMENT,
    ION,
    PME,
    ElementProxigram,
    Quantity,
    decomposition_of,
    quantity_proxigrams,
)

# species 0 = FeO, 1 = Fe, 2 = O2: elements Fe (column 0) and O (column 1)
COMPOSITION = [(("Fe", 1), ("O", 1)), (("Fe", 1),), (("O", 2),)]
FIELDS = ("edges", "fraction", "n_ions", "fraction_err")


def _species(data, seed=3):
    """Species 0/1/-1 of `synth.with_species`, with a share of 1 turned into 2 and of -1 into -2
    (ambiguous)."""
    rng = np.random.default_rng(seed)
    species = synth.with_species(data, seed=seed)
    species[(species == 1) & (rng.random(species.size) < 0.4)] = 2
    species[(species == -1) & (rng.random(species.size) < 0.5)] = -2
    return species


def _plane(data):
    return Plane(np.asarray(data.centre, dtype=np.float64), np.array([0.0, 0.0, 1.0]), 0.0, np.zeros(3))


def _assert_same(actual, expected):
    assert type(actual) is type(expected)
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), err_msg=name)


@pytest.mark.parametrize("masked", [False, True])
def test_pme_and_ion_concentrations_are_bit_for_bit_those_of_a_pass_of_their_own(masked):
    data = synth.sphere(seed=4)
    species = _species(data)
    plane = _plane(data)
    edges = np.arange(-20.0, 20.0 + 1e-9, 0.5)
    mask = (lambda x, y, z: x < data.centre[0] + 5.0) if masked else None
    quantities = [Quantity(PME), Quantity(ION, 0), Quantity(ION, 2), Quantity(ELEMENT, 1)]
    curves = quantity_proxigrams(
        data.x, data.y, data.z, data.mult, species, quantities, plane, edges, event=data.event,
        decomposition=decomposition_of(COMPOSITION), ion_mask=mask,
    )  # fmt: skip
    _assert_same(curves[0], multiplicity_proxigram(data.x, data.y, data.z, data.mult, plane, bins=edges, event=data.event, ion_mask=mask))
    for curve, target in ((curves[1], 0), (curves[2], 2)):
        _assert_same(curve, concentration_proxigram(data.x, data.y, data.z, species, target, plane, bins=edges, event=data.event, ion_mask=mask))
    assert isinstance(curves[3], ElementProxigram)


def test_a_single_quantity_is_bit_for_bit_the_same_whatever_else_is_selected():
    data = synth.sphere(seed=5)
    species = _species(data)
    plane = _plane(data)
    edges = np.arange(-15.0, 15.0 + 1e-9, 1.0)
    decomposition = decomposition_of(COMPOSITION)
    alone = quantity_proxigrams(data.x, data.y, data.z, data.mult, species, [Quantity(ELEMENT, 0)], plane, edges,
                                event=data.event, decomposition=decomposition)[0]  # fmt: skip
    among = quantity_proxigrams(
        data.x, data.y, data.z, data.mult, species, [Quantity(PME), Quantity(ELEMENT, 1), Quantity(ELEMENT, 0)], plane,
        edges, event=data.event, decomposition=decomposition,
    )[2]  # fmt: skip
    for name in (*FIELDS, "atoms", "n_atoms"):
        np.testing.assert_array_equal(getattr(among, name), getattr(alone, name), err_msg=name)


def test_the_cylinder_profile_of_pme_and_an_ion_is_bit_for_bit_the_one_of_its_own():
    data = synth.sphere(seed=6)
    species = _species(data)
    cylinder = Cylinder(tuple(data.centre), (0.3, 0.1, 1.0), 8.0, 30.0)
    edges = cylinder.profile_edges(0.5)
    curves = quantity_proxigrams(
        data.x, data.y, data.z, data.mult, species, [Quantity(PME), Quantity(ION, 1)], None, edges, event=data.event,
        ion_mask=cylinder.contains, position=cylinder.position,
    )  # fmt: skip
    _assert_same(curves[0], multiplicity_cylinder_profile(data.x, data.y, data.z, data.mult, cylinder, 0.5, event=data.event))
    _assert_same(curves[1], concentration_cylinder_profile(data.x, data.y, data.z, species, 1, cylinder, 0.5, event=data.event))


@pytest.mark.parametrize("exclude_cut", [False, True])
def test_the_feature_curves_of_pme_and_an_ion_are_bit_for_bit_those_of_their_own_pass(exclude_cut):
    data = synth.sphere(seed=7)
    species = _species(data)
    counts = multiplicity_counts(data.x, data.y, data.z, data.mult, 2.0)
    field, valid = iso.isosurface_field(counts.multi_volume, counts.count_volume, 5, 2.0, 2.0, 0.0)
    grid = iso.Grid((counts.x_edges, counts.y_edges, counts.z_edges))
    labels, features = iso.find_features(field, valid, 0.6, grid, counts.count_volume, "above", 1,
                                         numerator_volume=counts.multi_volume)  # fmt: skip
    distance = iso.SignedDistance.build(field, valid, 0.6, grid, labels, [f.label for f in features], "above")
    distances = [distance, iso.SignedDistance.build(field, valid, 0.6, grid, labels, [features[0].label], "above")]
    edges = np.arange(-8.0, 8.0 + 1e-9, 0.5)
    quantities = [Quantity(PME), Quantity(ION, 0), Quantity(ELEMENT, 0)]
    curves = iso.feature_quantity_proxigrams(
        distances, data.x, data.y, data.z, data.mult, species, quantities, edges, event=data.event,
        decomposition=decomposition_of(COMPOSITION), exclude_cut=exclude_cut,
    )  # fmt: skip
    pme = iso.multiplicity_feature_proxigrams(distances, data.x, data.y, data.z, data.mult, edges, event=data.event, exclude_cut=exclude_cut)
    ion = iso.concentration_feature_proxigrams(distances, data.x, data.y, data.z, species, 0, edges, event=data.event, exclude_cut=exclude_cut)
    assert len(curves) == 2
    for k in range(2):
        _assert_same(curves[k][0], pme[k])
        _assert_same(curves[k][1], ion[k])


def test_every_bins_composition_is_the_composition_tabs_of_the_ions_in_that_bin():
    """The decomposition per bin is `atomic_composition` -- the Composition tab's -- on the ions of the
    bin: the same atom counts, fractions and errors over events."""
    data = synth.sphere(seed=8)
    species = _species(data)
    plane = _plane(data)
    edges = np.arange(-12.0, 12.0 + 1e-9, 2.0)
    decomposition = decomposition_of(COMPOSITION)
    assert decomposition.elements == ["Fe", "O"]
    curves = quantity_proxigrams(
        data.x, data.y, data.z, data.mult, species, [Quantity(ELEMENT, 0), Quantity(ELEMENT, 1)], plane, edges,
        event=data.event, decomposition=decomposition,
    )  # fmt: skip
    distance = signed_distance_to_plane(data.x, data.y, data.z, plane)
    for k in range(edges.size - 1):
        last = k == edges.size - 2
        inside = (distance >= edges[k]) & ((distance <= edges[k + 1]) if last else (distance < edges[k + 1]))
        tab = atomic_composition(species[inside], COMPOSITION, event=data.event[inside])
        assert tab.element_names == ["Fe", "O"]
        for e, curve in enumerate(curves):
            assert curve.atoms[k] == tab.atom_counts[e] and curve.n_atoms[k] == tab.n_atoms_total
            assert curve.n_ions[k] == tab.n_assigned
            np.testing.assert_allclose(curve.fraction[k], tab.atom_fraction[e], rtol=1e-12)
            np.testing.assert_allclose(curve.fraction_err[k], tab.atom_fraction_err[e], rtol=1e-9)


def test_the_profile_over_the_whole_dataset_sums_to_the_composition_tabs_composition():
    data = synth.sphere(seed=10)
    species = _species(data)
    plane = _plane(data)
    edges = np.arange(-40.0, 40.0 + 1e-9, 0.5)  # every ion inside
    curves = quantity_proxigrams(
        data.x, data.y, data.z, data.mult, species, [Quantity(ELEMENT, 0), Quantity(ELEMENT, 1)], plane, edges,
        event=data.event, decomposition=decomposition_of(COMPOSITION),
    )  # fmt: skip
    tab = atomic_composition(species, COMPOSITION, event=data.event)
    assert int(curves[0].n_atoms.sum()) == tab.n_atoms_total
    for e, curve in enumerate(curves):
        assert int(curve.atoms.sum()) == tab.atom_counts[e]
        np.testing.assert_allclose(curve.atoms.sum() / curve.n_atoms.sum(), tab.atom_fraction[e], rtol=1e-12)
    # one bin over everything: the very fraction and error of the Composition tab
    whole = quantity_proxigrams(
        data.x, data.y, data.z, data.mult, species, [Quantity(ELEMENT, 0), Quantity(ELEMENT, 1)], plane,
        np.array([-40.0, 40.0]), event=data.event, decomposition=decomposition_of(COMPOSITION),
    )  # fmt: skip
    for e, curve in enumerate(whole):
        np.testing.assert_allclose(curve.fraction[0], tab.atom_fraction[e], rtol=1e-12)
        np.testing.assert_allclose(curve.fraction_err[0], tab.atom_fraction_err[e], rtol=1e-9)


def test_known_molecular_ions_in_known_shares_give_the_atomic_fractions_within_their_error():
    """On one side of the plane FeO and Fe in equal shares (Fe 2/3, O 1/3 of the atoms), on the other
    O2 and Fe in equal shares (Fe 1/3, O 2/3): every well-filled bin away from the plane within four
    errors of that; ambiguous and unranged ions change nothing."""
    rng = np.random.default_rng(12)
    n_events = 40_000
    sizes = rng.choice([1, 2, 3], size=n_events, p=[0.5, 0.3, 0.2])
    event = np.repeat(np.arange(n_events), sizes)
    mult = np.repeat(sizes, sizes)
    z_event = rng.uniform(-10.0, 10.0, n_events)
    z = z_event[event] + rng.normal(0.0, 0.05, event.size)
    x, y = rng.uniform(0, 20, event.size), rng.uniform(0, 20, event.size)
    left = z_event[event] < 0
    species = np.where(rng.random(event.size) < 0.5, np.where(left, 0, 2), 1)
    noise = rng.random(event.size)
    species[noise < 0.05] = -1
    species[(noise >= 0.05) & (noise < 0.08)] = -2
    plane = Plane(np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.0, np.zeros(3))
    edges = np.arange(-10.0, 10.0 + 1e-9, 1.0)
    fe, o = quantity_proxigrams(
        x, y, z, mult, species, [Quantity(ELEMENT, 0), Quantity(ELEMENT, 1)], plane, edges, event=event,
        decomposition=decomposition_of(COMPOSITION),
    )  # fmt: skip
    centre = (edges[:-1] + edges[1:]) / 2
    away = np.abs(centre) > 1.0
    for curve, below, above in ((fe, 2 / 3, 1 / 3), (o, 1 / 3, 2 / 3)):
        expected = np.where(centre < 0, below, above)
        pull = (curve.fraction - expected)[away] / curve.fraction_err[away]
        assert np.all(np.isfinite(pull)) and np.abs(pull).max() < 4, pull
    np.testing.assert_allclose(fe.fraction + o.fraction, 1.0, rtol=1e-12)


def test_an_ion_or_element_needs_the_species_and_an_element_the_decomposition():
    data = synth.sphere(seed=1)
    edges = np.array([-1.0, 0.0, 1.0])
    plane = _plane(data)
    with pytest.raises(ValueError, match="species"):
        quantity_proxigrams(data.x, data.y, data.z, data.mult, None, [Quantity(ION, 0)], plane, edges, event=data.event)
    with pytest.raises(ValueError, match="decomposition"):
        quantity_proxigrams(data.x, data.y, data.z, data.mult, _species(data), [Quantity(ELEMENT, 0)], plane, edges,
                            event=data.event)  # fmt: skip
    with pytest.raises(ValueError):
        Quantity(ION)
    assert quantity_proxigrams(data.x, data.y, data.z, data.mult, None, [], plane, edges, event=data.event) == []
