"""Decay channels from a range file and their tracks (issue #26, part 1)."""

import numpy as np

from lime_apt.analysis.decay_tracks import (
    apparent_mass_to_charge,
    canonical_composition,
    decay_channels,
    isotopologue_masses,
    range_file_decay_ions,
)
from lime_apt.io.rrng import RrngData

E = 1.602176634e-19
U = 1.66053906660e-27


def _ranges(*entries):
    """RrngData from (lower, upper, composition) entries, sorted by lower bound here."""
    entries = sorted(entries, key=lambda e: e[0])
    compositions, species = [], []
    for _, _, composition in entries:
        if composition not in compositions:
            compositions.append(composition)
        species.append(compositions.index(composition))
    names = ["".join(f"{e}{c if c > 1 else ''}" for e, c in comp) for comp in compositions]
    return RrngData(
        species_names=names,
        species_colors=[None] * len(names),
        species_composition=compositions,
        n_atoms=np.array([sum(c for _, c in comp) for comp in compositions], dtype=np.int64),
        range_lower=np.array([lo for lo, _, _ in entries]),
        range_upper=np.array([hi for _, hi, _ in entries]),
        range_species=np.array(species, dtype=np.int64),
        overlaps=[],
    )


GE = (("Ge", 1),)
TE = (("Te", 1),)


# --- the track formula -------------------------------------------------------------------------


def test_track_ends_at_the_fragments_own_peaks_and_at_the_parent_on_the_diagonal():
    m_a, m_b = 120.9038, 127.9045
    x, y = apparent_mass_to_charge(m_a, 1, m_b, 1, np.array([1.0, 0.0]))
    np.testing.assert_allclose(x, [m_a, (m_a + m_b) / 2], rtol=1e-14)
    np.testing.assert_allclose(y, [m_b, (m_a + m_b) / 2], rtol=1e-14)
    # unequal charges: Sb2Te3 3+ -> SbTe2 2+ + SbTe+
    x, y = apparent_mass_to_charge(376.7, 2, 248.8, 1, np.array([1.0, 0.0]))
    np.testing.assert_allclose(x, [376.7 / 2, (376.7 + 248.8) / 3], rtol=1e-14)
    np.testing.assert_allclose(y, [248.8, (376.7 + 248.8) / 3], rtol=1e-14)


def test_track_is_a_straight_segment_in_reciprocal_coordinates():
    """1/x = (n/M)(1 - alpha) + (q/m) alpha: linear in alpha, so equal steps in alpha are equal
    steps in (1/x, 1/y)."""
    alpha = np.linspace(0.0, 1.0, 11)
    x, y = apparent_mass_to_charge(248.8, 1, 376.7, 1, alpha)
    u, v = 1 / x, 1 / y
    np.testing.assert_allclose(np.diff(u), np.diff(u)[0], rtol=1e-9)
    np.testing.assert_allclose(np.diff(v), np.diff(v)[0], rtol=1e-9)
    np.testing.assert_allclose(u, 2 / (248.8 + 376.7) * (1 - alpha) + alpha / 248.8, rtol=1e-13)


def _time_at_rest(m, q, v0, r_tip, r_end):
    v_inf = np.sqrt(2 * q * E * v0 / (m * U))
    x = r_end / r_tip
    return r_tip / v_inf * (np.sqrt(x * (x - 1)) + np.log(np.sqrt(x) + np.sqrt(x - 1)))


def _time_from(m, q, v_start, r_start, v0, r_tip, r_end, n=200_000):
    r = np.geomspace(r_start, r_end, n)
    energy = 0.5 * m * U * v_start**2 + q * E * v0 * (r_tip / r_start - r_tip / r)
    inv_v = 1.0 / np.sqrt(2 * energy / (m * U))
    return float(np.sum(0.5 * (inv_v[1:] + inv_v[:-1]) * np.diff(r)))


def test_track_formula_matches_a_time_of_flight_integration():
    """Exact flight time in the tip potential V0 R / r, acceleration included, calibrated like an
    instrument (t = k sqrt(m/q)); the dissociation study's simulation (not published): 1.8e-7."""
    m_a, m_b, n = 120.9038, 127.9045, 2
    v0, r_tip, flight = 5000.0, 50e-9, 0.1
    r_det = r_tip + flight
    k = _time_at_rest(1.0, 1.0, v0, r_tip, r_det)
    worst = 0.0
    for alpha in (0.9, 0.5, 0.1, 0.01):
        r_d = r_tip / alpha
        v_d = np.sqrt(2 * n * E * v0 * (1 - alpha) / ((m_a + m_b) * U))
        t_parent = _time_at_rest(m_a + m_b, n, v0, r_tip, r_d)
        formula = apparent_mass_to_charge(m_a, 1, m_b, 1, alpha)
        for m, apparent in ((m_a, formula[0]), (m_b, formula[1])):
            simulated = ((t_parent + _time_from(m, 1, v_d, r_d, v0, r_tip, r_det)) / k) ** 2
            worst = max(worst, abs(simulated - apparent) / apparent)
    assert worst < 1e-6


# --- ions and channels from the range file -----------------------------------------------------


def test_element_order_of_the_range_file_does_not_matter():
    """F1 of the plan: the study compared compositions in file order, so `Te:3 Ge:3` did not
    match the fragments `Ge:1 Te:1` etc. of the other species (on a measured range file: 9 channels instead of 14)."""
    ranges = _ranges(
        (69.5, 76.5, GE),
        (119.5, 130.5, TE),
        (97.5, 102.0, (("Te", 1), ("Ge", 1))),  # TeGe 2+, written Te first
        (196.0, 206.0, (("Ge", 1), ("Te", 1))),  # GeTe+
        (161.0, 168.0, (("Ge", 1), ("Te", 2))),  # GeTe2 2+
    )
    labels = [c.label for c in decay_channels(ranges).channels]
    assert labels == ["TeGe 2+ -> Ge+ + Te+", "GeTe2 2+ -> Te+ + GeTe+"]
    assert canonical_composition((("Te", 3), ("Ge", 3))) == (("Ge", 3), ("Te", 3))


def test_charge_comes_from_the_isotopologue_test_with_the_tolerance_of_charge_states():
    """F2 of the plan: a Ga range at 34.50-34.54 Da holds no Ga isotope at any charge, but 69Ga 2+
    (34.46) lies within the 0.1 Da tolerance of `charge_states`. A range with nothing within the
    tolerance is reported, not guessed."""
    ga = (("Ga", 1),)
    ranges = _ranges((34.50, 34.54, ga), (68.8, 69.1, ga), (20.0, 20.1, (("Al", 1),)))
    ions, unresolved = range_file_decay_ions(ranges)
    assert {(ion.label, idx) for ion, idx in ions.items()} == {("Ga 2+", (1,)), ("Ga+", (2,))}
    assert unresolved == (0,)
    ions, unresolved = range_file_decay_ions(ranges, tolerance=0.0)
    assert {ion.label for ion in ions} == {"Ga+"}
    assert unresolved == (0, 1)


def test_neutral_fragments_and_fragments_at_another_charge_are_not_channels():
    ranges = _ranges(
        (69.5, 76.5, GE),
        (97.5, 102.0, (("Ge", 1), ("Te", 1))),  # GeTe 2+, but Te only at 2+
        (59.5, 65.5, TE),  # Te 2+
    )
    assert decay_channels(ranges).channels == ()


def test_a_fragment_at_the_parent_m_n_makes_the_channel_degenerate():
    sb_te = (("Sb", 1), ("Te", 1))
    ranges = _ranges((244.0, 256.0, sb_te), (240.0, 243.9, (("Sb", 2), ("Te", 2))))
    (channel,) = decay_channels(ranges).channels
    assert channel.label == "Sb2Te2 2+ -> SbTe+ + SbTe+"
    assert channel.degenerate
    assert abs(channel.track_weight.sum() - 1) < 1e-12


def test_isotopologues_merge_close_masses_and_drop_rare_ones():
    masses = isotopologue_masses((("Al", 2),))
    assert len(masses) == 1 and abs(masses[0][0] - 2 * 26.98153853) < 1e-9
    te = isotopologue_masses(TE)
    # 120Te (0.09 %) is below 1 % of 130Te (34 %), 123Te (0.89 %) above
    assert [round(m) for m, _ in te] == [122, 123, 124, 125, 126, 128, 130]


