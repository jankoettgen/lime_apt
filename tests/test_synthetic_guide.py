"""The synthetic dataset of the user guide's pictures (`tests/synthetic_guide.py`, issue #118) is what
the guide says it is: LIME's own reader loads it, and its observed multiplicity distribution is the
binomially thinned 1 + Poisson of `LAMBDA` and `EFFICIENCY` over `EVENTS` events, plus the `DECAYS`
decays, each a double event of its two fragments."""

import numpy as np
import synthetic_guide as sg

from lime_apt.io.epos import read_epos
from lime_apt.io.rrng import read_rrng


def test_the_dataset_loads_and_has_the_multiplicity_distribution_it_was_drawn_from(tmp_path):
    epos_path, rrng_path = sg.write_dataset(tmp_path)
    epos = read_epos(epos_path)  # asserts the ipp convention
    ranges = read_rrng(rrng_path)
    assert len(ranges.range_lower) >= 4
    first = np.r_[True, epos.event[1:] != epos.event[:-1]]
    sizes = epos.mult[first]
    assert sizes.size == sg.EVENTS + sg.DECAYS
    multiplicities, probabilities = sg.observed_probabilities()
    expected = probabilities * sg.EVENTS
    expected[multiplicities == 2] += sg.DECAYS
    observed = np.array([(sizes == m).sum() for m in multiplicities])
    # Multinomial counts: within five standard deviations of what was drawn.
    error = np.sqrt(probabilities * (1 - probabilities) * sg.EVENTS)
    assert np.all(np.abs(observed - expected) < 5 * error + 1)


def test_the_dataset_is_the_same_on_every_run(tmp_path):
    first = sg.write_dataset(tmp_path / "a")
    second = sg.write_dataset(tmp_path / "b")
    for one, other in zip(first, second, strict=True):
        assert one.read_bytes() == other.read_bytes()


def test_the_dead_time_variant_has_no_pair_inside_the_dead_time_and_loads(tmp_path):
    """The variant for the Dead time tab: LIME's reader loads it (ipp convention), its ions of an
    event are in the order of their time of flight, no pair of hits of one event lies inside the dead
    time window (a gap at small ToF difference and distance), and it lost some hits but few."""
    from lime_apt.core.pairs import event_pairs

    epos_path, _ = sg.write_dataset(tmp_path, dead_time=True)
    assert epos_path.name == f"{sg.NAME_DEAD_TIME}.epos"
    epos = read_epos(epos_path)
    i, j = event_pairs(epos.mult, epos.event)
    late = epos.tof[j].astype(float) - epos.tof[i].astype(float)
    assert np.all(late >= 0), "the ions of an event are not in the order of their time of flight"
    distance = np.hypot(epos.det_x[i].astype(float) - epos.det_x[j], epos.det_y[i].astype(float) - epos.det_y[j])
    inside = late < sg.dead_time_window(distance) - 1e-3  # float32 coordinates
    assert inside.sum() == 0
    # Close pairs that the dead time spared: just outside the window, so there is a visible edge.
    assert np.sum((distance < 2.0) & (late < 2 * sg.DEAD_TIME_NS)) > 100
    standard = read_epos(sg.write_dataset(tmp_path / "standard")[0])
    lost = 1 - epos.m_n.size / standard.m_n.size
    assert 0.001 < lost < 0.1
    assert np.unique(epos.event).size == np.unique(standard.event).size  # no event lost as a whole


def test_the_succession_variant_has_co_after_al_sooner_and_closer_but_not_al_after_co(tmp_path):
    """The variant for the Succession tab: LIME's reader loads it, the multiplicity distribution is the
    standard one, and of consecutive single events Co after Al lands close and in the next pulse far
    more often than Al after Co, which stays at chance."""
    epos_path, _ = sg.write_dataset(tmp_path, succession=True)
    assert epos_path.name == f"{sg.NAME_SUCCESSION}.epos"
    epos = read_epos(epos_path)
    standard = read_epos(sg.write_dataset(tmp_path / "standard")[0])
    assert np.array_equal(epos.mult, standard.mult)
    first = np.flatnonzero(np.r_[True, epos.event[1:] != epos.event[:-1]])
    single = epos.mult[first] == 1
    species = sg.species_of(epos.m_n[first].astype(float))
    names = list(sg.sd.ranges().species_names)
    al, co = names.index("Al"), names.index("Co")
    both = single[:-1] & single[1:]
    distance = np.hypot(np.diff(epos.det_x[first].astype(float)), np.diff(epos.det_y[first].astype(float)))
    next_pulse = epos.pslep[first][1:] == 1

    def shares(a, b):
        chosen = both & (species[:-1] == a) & (species[1:] == b)
        return chosen.sum(), np.mean(distance[chosen] < 2.0), np.mean(next_pulse[chosen])

    n_al_co, close_al_co, next_al_co = shares(al, co)
    n_co_al, close_co_al, next_co_al = shares(co, al)
    assert n_al_co > 1000 and n_co_al > 1000
    assert close_al_co > 0.15 and close_co_al < 0.02
    assert next_al_co > 2 * next_co_al


def test_the_structured_dataset_has_its_boundary_spheres_and_field_and_loads(tmp_path):
    """The dataset for the tabs Field, Interface and 3D volume: LIME's reader loads it (ipp
    convention); the Field tab's detection finds the pair Al ++/+; the Co share and the local PME
    are those it was drawn with above and below the boundary and in the spheres; Al2+ is more
    frequent in the middle of the detector than at its rim; the events run from the top down."""
    from lime_apt.analysis.charge_states import charge_state_pairs
    from lime_apt.io.rrng import assign_species

    epos_path, rrng_path = sg.write_structured_dataset(tmp_path)
    assert epos_path.name == f"{sg.NAME_STRUCTURE}.epos"
    epos = read_epos(epos_path)
    ranges = read_rrng(rrng_path)
    assert [(p.element, p.n_low) for p in charge_state_pairs(ranges)] == [("Al", 1)]
    species = assign_species(epos.m_n, ranges)
    z = epos.z.astype(float)
    centres = np.array([c for c, _ in sg.STRUCTURE_SPHERES])
    radii = np.array([r for _, r in sg.STRUCTURE_SPHERES])
    xyz = np.c_[epos.x, epos.y, z]
    distance = np.linalg.norm(xyz[:, None, :] - centres[None], axis=2) - radii  # < 0 inside a sphere
    in_sphere = (distance < -1.5).any(axis=1)
    far = (distance > 1.5).all(axis=1)
    ranged = species >= 0
    co = species == list(ranges.species_names).index("Co")
    multiple = epos.mult > 1
    for region, co_share, pme in (
        (far & (z > sg.BOUNDARY_Z + 1.5), sg.CO_ABOVE, sg.PME_ABOVE),
        (far & (z < sg.BOUNDARY_Z - 1.5), sg.CO_BELOW, sg.PME_BELOW),
        (in_sphere, None, sg.PME_INSIDE),
    ):
        assert abs(multiple[region].mean() - pme) < 0.01
        if co_share is not None:
            assert abs(co[region & ranged].mean() - co_share) < 0.02
    al = ranged & ~co
    high = al & (epos.m_n < 20)
    radius = np.hypot(epos.det_x, epos.det_y)
    middle, rim = al & (radius < 8), al & (radius > 22)
    assert high[middle].sum() / middle.sum() > 2 * high[rim].sum() / rim.sum()
    first = np.r_[True, epos.event[1:] != epos.event[:-1]]
    # the top first: z of the first ions falls, but for the jitter of two ions (0.3 nm each, so more than
    # 7 standard deviations of their difference below 3 nm)
    assert np.all(np.diff(z[first]) < 3.0) and z[first][:1000].mean() > z[first][-1000:].mean() + 80
    assert sg.write_structured_dataset(tmp_path / "again")[0].read_bytes() == epos_path.read_bytes()


def test_the_series_has_less_al2_and_fewer_multiple_events_from_one_measurement_to_the_next(tmp_path):
    from lime_apt.io.rrng import assign_species

    shares = []
    for k in range(3):
        epos_path, rrng_path = sg.write_structured_dataset(tmp_path, measurement=k)
        assert epos_path.name == f"{sg.NAME_SERIES}{k}.epos"
        epos = read_epos(epos_path)
        species = assign_species(epos.m_n, read_rrng(rrng_path))
        al = species == 0
        shares.append(((epos.m_n[al] < 20).mean(), (epos.mult > 1).mean()))
    assert shares[0][0] > shares[1][0] > shares[2][0] and shares[0][1] > shares[1][1] > shares[2][1]
