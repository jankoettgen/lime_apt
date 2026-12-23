"""The fast analyses against their reference implementations (`lime_apt.reference`, issue #36).

Every analysis behind a tab has a second, short implementation written to be read. Here both
run on the same data and must give the same numbers, here on a small synthetic dataset (the fixture
`data`); the same checks run on measured data outside the published tests.
"Same" is bit-identical unless a check says otherwise and why.

The counter-checks at the end build an error into a reference on purpose and require the
comparison to fail: a comparison that cannot fail proves nothing.
"""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
from synthetic import make_epos_file

from lime_apt import reference
from lime_apt.analysis import (
    coevaporation,
    composition,
    correlation,
    detector,
    field,
    interface,
    multiplicity,
    spectrum,
    split_events,
    succession,
)
from lime_apt.analysis.charge_states import ChargeStatePair, charge_state_pairs
from lime_apt.analysis.depth import DepthDirection, profile_over_depth
from lime_apt.core.pairs import event_pairs
from lime_apt.io.epos import read_epos
from lime_apt.io.field_coefficients import csr_coefficients_for
from lime_apt.io.rrng import RrngData, assign_species

EPOS_FIELDS = ("x", "y", "z", "m_n", "tof", "v_dc", "v_pulse", "det_x", "det_y", "pslep", "ipp", "mult", "event")


def _first_events(data, n_events):
    """The first `n_events` events of `data` as arrays in memory."""
    n_ions = int(np.searchsorted(data.event, n_events))
    return SimpleNamespace(**{name: np.array(getattr(data, name)[:n_ions]) for name in EPOS_FIELDS})


def _synthetic_ranges():
    """Four species on the synthetic masses (uniform over 1 to 200 Da): two atomic, two molecular.

    The ranges 3 and 4 overlap and belong to different species, the ranges 5 and 6 touch, and
    much of the mass axis is in no range.
    """
    composition = [(("A", 1),), (("B", 1),), (("A", 1), ("B", 1)), (("B", 3),)]
    lower = np.array([5.0, 40.0, 70.0, 85.0, 110.0, 130.0, 150.0])
    upper = np.array([30.0, 60.0, 90.0, 100.0, 130.0, 140.0, 180.0])
    return RrngData(
        species_names=["A", "B", "AB", "B3"],
        species_colors=[None] * 4,
        species_composition=composition,
        n_atoms=np.array([sum(count for _, count in c) for c in composition]),
        range_lower=lower,
        range_upper=upper,
        range_species=np.array([0, 1, 2, 3, 0, 1, 2]),
        overlaps=[(2, 3)],
    )


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """4000 events of 1 to 5 ions with random masses, positions and flight times."""
    path = tmp_path_factory.mktemp("reference") / "synthetic.epos"
    multiplicities = np.random.default_rng(1).choice([1, 2, 3, 4, 5], size=4000, p=[0.6, 0.25, 0.1, 0.04, 0.01])
    make_epos_file(path, multiplicities, seed=2)
    data = _first_events(read_epos(path), multiplicities.size)
    data.m_n[:50] = 130.0  # exactly on the boundary two ranges share
    data.ranges = _synthetic_ranges()
    data.species_index = assign_species(data.m_n, data.ranges, on_overlap="mark")
    return data


@pytest.fixture(params=["synthetic"])
def data(request):
    return request.getfixturevalue(request.param)


def assert_same(fast, ref, close=()):
    """Every entry of the reference result `ref` equals the field of that name of `fast`.

    Bit-identical (NaN equal to NaN), except the names in `close`, which may differ by rounding
    (relative 1e-9): the check that passes them says why.
    """
    for name, expected in ref.items():
        actual = getattr(fast, name)
        if name in close:
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=0, equal_nan=True, err_msg=name)
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=name)


# --- the pairs and their control ---------------------------------------------------------------


def check_pairs(data):
    i, j = event_pairs(data.mult, data.event)
    ref_i, ref_j = reference.pairs.pairs_within_events(data.event)
    assert i.size > 0
    np.testing.assert_array_equal(i, ref_i)
    np.testing.assert_array_equal(j, ref_j)


def test_pairs(data):
    check_pairs(data)


# --- Saxey correlation -------------------------------------------------------------------------


def check_saxey_histogram(data):
    i, j = event_pairs(data.mult, data.event)
    fast = correlation.saxey_histogram(data.m_n, i, j, bin_width=0.1, mass_range=(0.0, 200.0), dtype=np.float64)
    ref = reference.saxey.saxey_histogram(data.m_n, i, j, bin_width=0.1, mass_range=(0.0, 200.0))
    assert ref["counts"].sum() > 0
    assert_same(fast, ref)


def check_saxey_significance(data):
    """Same seed, same draws: the control of the reference is the control of the fast version."""
    i, j = event_pairs(data.mult, data.event)
    settings = {"bin_width": 1.0, "mass_range": (0.0, 200.0), "window": 100, "mixes": 3, "seed": 5}
    fast = correlation.saxey_correlation_significance(data.m_n, data.event, i, j, **settings)
    ref = reference.saxey.saxey_correlation_significance(data.m_n, data.event, i, j, **settings)
    assert np.isfinite(ref["significance"]).any()
    assert_same(fast, ref)


def test_saxey_histogram(data):
    check_saxey_histogram(data)


def test_saxey_significance(data):
    check_saxey_significance(data)


# --- pair correlation g(r) ---------------------------------------------------------------------


def check_pair_correlation(data, multiplicity_range=None):
    i, j = event_pairs(data.mult, data.event)
    settings = {"bins": np.linspace(0.0, 20.0, 101), "window": 100, "seed": 3, "mixes": 3, "multiplicity_range": multiplicity_range}
    fast = detector.pair_correlation(data.det_x, data.det_y, data.event, i, j, **settings)
    ref = reference.pair_correlation.pair_correlation(data.det_x, data.det_y, data.event, i, j, **settings)
    assert ref["control_hist"].sum() > 0
    assert_same(fast, ref)


def test_pair_correlation(data):
    check_pair_correlation(data)


def test_pair_correlation_in_a_multiplicity_range(data):
    check_pair_correlation(data, multiplicity_range=(2, 3))


def test_pair_correlation_with_a_bin_count(data):
    """A bin count instead of edges: both take the range from the real distances."""
    i, j = event_pairs(data.mult, data.event)
    fast = detector.pair_correlation(data.det_x, data.det_y, data.event, i, j, bins=40, mixes=2)
    ref = reference.pair_correlation.pair_correlation(data.det_x, data.det_y, data.event, i, j, bins=40, mixes=2)
    assert_same(fast, ref)


def check_multiples_vs_successive_singles(data, multiplicity_range=None):
    i, j = event_pairs(data.mult, data.event)
    # The synthetic pulse gaps are 1 to 999, the real ones mostly 1 to a few hundred.
    settings = {"bins": np.linspace(0.0, 20.0, 101), "max_pulse_gap": 150, "multiplicity_range": multiplicity_range}
    fast = detector.multiples_vs_successive_singles(data.det_x, data.det_y, data.event, data.pslep, i, j, **settings)
    ref = reference.pair_correlation.multiples_vs_successive_singles(
        data.det_x, data.det_y, data.event, data.pslep, i, j, **settings
    )
    assert ref["n_single_pairs"] > 0
    assert_same(fast, ref)


def test_multiples_vs_successive_singles(data):
    check_multiples_vs_successive_singles(data)
    check_multiples_vs_successive_singles(data, multiplicity_range=(3, 5))


# --- dead-time histogram -----------------------------------------------------------------------


def check_dead_time(data, multiplicity_range=None):
    i, j = event_pairs(data.mult, data.event)
    settings = {"distance_bins": np.linspace(0.0, 20.0, 41), "tof_bins": np.linspace(-5.0, 200.0, 83)}
    fast = detector.dead_time_histogram(
        data.det_x, data.det_y, data.tof, i, j, mult=data.mult, multiplicity_range=multiplicity_range, **settings
    )
    ref = reference.dead_time.dead_time_histogram(
        data.det_x, data.det_y, data.tof, i, j, mult=data.mult, multiplicity_range=multiplicity_range, **settings
    )
    assert ref["counts"].sum() > 0
    assert_same(fast, ref)


def test_dead_time(data):
    check_dead_time(data)
    check_dead_time(data, multiplicity_range=(2, 2))


# --- ranging -----------------------------------------------------------------------------------


def check_ranging(data, ranges):
    fast = assign_species(data.m_n, ranges, on_overlap="mark")
    ref = reference.ranging.assign_species(data.m_n, ranges.range_lower, ranges.range_upper, ranges.range_species)
    assert np.any(fast >= 0) and np.any(fast == -1)
    np.testing.assert_array_equal(fast, ref)


def test_ranging(data):
    check_ranging(data, data.ranges)


def test_ranging_on_a_shared_boundary(synthetic):
    """A mass on a boundary two ranges share goes to the upper range (ranges are half-open), with
    an overlap elsewhere in the file and without one."""
    assert synthetic.ranges.overlaps
    assert np.all(synthetic.species_index[:50] == 1)
    ranges = _synthetic_ranges()
    ranges.range_upper[2] = 80.0
    ranges.overlaps = []
    check_ranging(synthetic, ranges)
    assert np.all(assign_species(synthetic.m_n[:50], ranges, on_overlap="mark") == 1)


def test_ranging_on_an_upper_end_without_a_neighbour(synthetic):
    """The upper end of a range is not part of it: a mass exactly there is in no range."""
    m_n = np.array([30.0, 100.0, 140.0, 180.0], dtype=np.float32)
    for overlapping in (True, False):
        ranges = _synthetic_ranges()
        if not overlapping:
            ranges.range_upper[2] = 80.0
            ranges.overlaps = []
        fast = assign_species(m_n, ranges, on_overlap="mark")
        ref = reference.ranging.assign_species(m_n, ranges.range_lower, ranges.range_upper, ranges.range_species)
        np.testing.assert_array_equal(fast, ref)
        assert np.all(fast == -1)


# --- events split across pulses -------------------------------------------------------------------

# Sums over blocks and over mixes in another order, and the error over events written out per
# event instead of from sums of squares: the last bits may differ.
SPLIT_EVENTS_CLOSE = (
    "next_pulse_fraction_err", "entirely_later_err", "within_err", "excess", "excess_err", "histogram_shuffled",
    "before_shuffled", "late_fraction", "late_fraction_err",
)  # fmt: skip
SPLIT_EVENTS_CLASSES = ((1, 1), (2, 4), (3, None))


def _with_pulse_gaps(data):
    """The pulse gaps of the events, per ion as recorded. The synthetic file has uniform random
    gaps with hardly any of 1; it gets gaps of which 40 % are 1 and 30 % are 2 to 10."""
    if np.mean(data.pslep[data.pslep > 0] == 1) > 0.005:
        return data.pslep
    pslep = np.zeros_like(data.pslep)
    first = data.pslep > 0
    pslep[first] = np.random.default_rng(3).choice([1, 2, 7, 50], size=int(first.sum()), p=[0.4, 0.15, 0.15, 0.3])
    return pslep


def check_split_events(data, **settings):
    pslep = _with_pulse_gaps(data)
    fast = split_events.split_event_diagnosis(data.tof, data.event, pslep, classes=SPLIT_EVENTS_CLASSES, **settings)
    ref = reference.split_events.split_event_diagnosis(data.tof, data.event, pslep, SPLIT_EVENTS_CLASSES, **settings)
    assert fast.n_pairs[0] > 100 and fast.n_pairs_later[0] > 100 and fast.n_pairs_shuffled[0] > 100
    assert ref["histogram_shuffled"].sum() > 0 and np.isfinite(ref["excess_err"][0])
    assert_same(fast, ref, close=SPLIT_EVENTS_CLOSE)


def test_split_events(data):
    check_split_events(data)
    check_split_events(data, window_ns=120.0, mixes=2, seed=9, n_blocks=7, histogram_range_ns=(-300.0, 900.0), bin_width_ns=25.0)


# --- mass spectrum, pulse statistics ------------------------------------------------------------


def test_mass_spectrum(data):
    fast = spectrum.mass_spectrum(data.m_n, 0.05, (0.0, 150.0))
    assert_same(fast, reference.mass_spectrum.mass_spectrum(data.m_n, 0.05, (0.0, 150.0)))
    fast = spectrum.mass_spectrum(data.m_n, 0.1, (0.0, 150.0), mult=data.mult, min_mult=2, max_mult=3)
    ref = reference.mass_spectrum.mass_spectrum(data.m_n, 0.1, (0.0, 150.0), mult=data.mult, min_mult=2, max_mult=3)
    assert ref["counts"].sum() > 0
    assert_same(fast, ref)


def test_pulse_statistics(data):
    fast = spectrum.pulse_statistics(data.pslep, data.mult, data.event)
    assert_same(fast, reference.pulse_statistics.pulse_statistics(data.pslep, data.event))


# --- multiplicity statistics --------------------------------------------------------------------

# The errors over events sum squared residuals; the fast version adds them event by event, the
# reference with `np.sum` (pairwise). Same terms, different order: the rounding of a sum over n
# events grows with n. Measured on 60 000 events of a measured dataset: up to 8e-13 relative (PME error).
ERRORS_OVER_EVENTS = ("pme_err", "fraction_err", "mean_err", "atom_fraction_err", "pme_err_volume")


def check_multiplicity_statistics(data):
    fast = multiplicity.multiplicity_statistics(data.mult, data.event)
    assert_same(fast, reference.multiplicity.multiplicity_statistics(data.mult, data.event), close=ERRORS_OVER_EVENTS)


def test_multiplicity_statistics(data):
    check_multiplicity_statistics(data)


def test_multiplicity_statistics_of_ranged_ions(data):
    arrays = (data.mult, data.event, data.species_index)
    fast = multiplicity.multiplicity_statistics_ranged_only(*arrays)
    assert_same(fast, reference.multiplicity.multiplicity_statistics_ranged_only(*arrays), close=ERRORS_OVER_EVENTS)
    fast = multiplicity.multiplicity_statistics_reranged(*arrays)
    assert_same(fast, reference.multiplicity.multiplicity_statistics_reranged(*arrays), close=ERRORS_OVER_EVENTS)


def check_efficiency_correction(data, efficiency):
    """Not required to be bit-identical: both solve a linear system whose matrix holds binomial
    coefficients, the fast version from `scipy.special.comb` (floating point), the reference from
    `math.comb` (exact integers). Measured, the results are identical on both datasets (at their
    multiplicities the coefficients are small integers either way); the tolerance is for higher
    multiplicities, where solving amplifies a rounding difference by the condition of the matrix."""
    stats = multiplicity.multiplicity_statistics(data.mult, data.event)
    fast = multiplicity.correct_multiplicity_for_efficiency(stats, efficiency, efficiency_err=0.02)
    ref = reference.multiplicity.correct_multiplicity_for_efficiency(
        stats.multiplicities, stats.event_counts, efficiency, efficiency_err=0.02
    )
    assert ref["pme"] > stats.pme
    assert np.all(ref["event_counts_err"] > 0)
    for name, expected in ref.items():
        np.testing.assert_allclose(getattr(fast, name), expected, rtol=1e-9, err_msg=name)


@pytest.mark.parametrize("efficiency", [0.8, 0.55])
def test_efficiency_correction(data, efficiency):
    check_efficiency_correction(data, efficiency)


# --- correlation histogram ----------------------------------------------------------------------


def check_correlation_histogram(data):
    fields = correlation.epos_correlation_fields(data)
    np.testing.assert_array_equal(fields["pslep"], reference.correlation_histogram.pulse_gap_per_ion(data.pslep, data.ipp))
    np.testing.assert_array_equal(
        fields["detector_radius"], reference.correlation_histogram.detector_radius(data.det_x, data.det_y)
    )
    settings = (60, (0.0, 40.0), 50, (0.0, 100.0))
    fast = correlation.correlation_histogram(fields["detector_radius"], fields["mass"], *settings)
    ref = reference.correlation_histogram.correlation_histogram(fields["detector_radius"], fields["mass"], *settings)
    assert ref["counts"].sum() > 0
    assert_same(fast, ref)


def test_correlation_histogram(data):
    check_correlation_histogram(data)


def check_pme_over_a_quantity(data, name):
    field = correlation.epos_correlation_fields(data)[name]
    fast = multiplicity.multiplicity_profile_by_field(field, data.mult, n_bins=25, event=data.event)
    ref = reference.correlation_histogram.multiplicity_profile_by_field(field, data.mult, data.event, n_bins=25)
    assert np.isfinite(ref["fraction_err"]).any()
    assert_same(fast, ref, close=ERRORS_OVER_EVENTS)


@pytest.mark.parametrize("name", ["pslep", "detector_radius", "voltage"])
def test_pme_over_a_quantity(data, name):
    check_pme_over_a_quantity(data, name)


# --- 3D PME volume ------------------------------------------------------------------------------


def check_pme_volume(data):
    bin_size = float(np.ptp(data.x)) / 6.0
    fast = multiplicity.multiplicity_volume(data.x, data.y, data.z, data.mult, bin_size, min_counts=5, event=data.event)
    ref = reference.pme_volume.multiplicity_volume(data.x, data.y, data.z, data.mult, data.event, bin_size, min_counts=5)
    assert np.isfinite(ref["pme_err_volume"]).any()
    assert_same(fast, ref, close=ERRORS_OVER_EVENTS)
    for axis in (0, 1, 2):
        assert_same(multiplicity.multiplicity_profile(fast, axis), reference.pme_volume.multiplicity_profile(ref, axis))
    return ref


def test_pme_volume(data):
    ref = check_pme_volume(data)
    profile = reference.pme_volume.multiplicity_profile(ref, 2)
    for sign in (-1.0, 1.0):
        expected = profile_over_depth(profile["edges"], profile["profile"], direction=DepthDirection(sign, sign, False))
        got = reference.pme_volume.profile_over_depth(profile["edges"], profile["profile"], sign < 0)
        np.testing.assert_array_equal(got[0], expected[0])
        np.testing.assert_array_equal(got[1], expected[1])


# --- composition --------------------------------------------------------------------------------


def check_composition(data):
    species, ranges, event = data.species_index, data.ranges, data.event
    n_species = len(ranges.species_names)
    assert_same(
        composition.species_distribution(species, n_species), reference.composition.species_distribution(species, n_species)
    )
    assert_same(
        composition.molecular_ion_fraction(species, ranges.n_atoms, event=event),
        reference.composition.molecular_ion_fraction(species, ranges.n_atoms, event),
        close=ERRORS_OVER_EVENTS,
    )
    assert_same(
        composition.mean_fragment_size(species, ranges.n_atoms, event=event),
        reference.composition.mean_fragment_size(species, ranges.n_atoms, event),
        close=ERRORS_OVER_EVENTS,
    )
    assert_same(
        composition.atomic_composition(species, ranges.species_composition, event=event),
        reference.composition.atomic_composition(species, ranges.species_composition, event),
        close=ERRORS_OVER_EVENTS,
    )


def test_composition(data):
    check_composition(data)


# --- co-evaporation -----------------------------------------------------------------------------


def check_coevaporation(data, m):
    """Not bit-identical: the fast version builds the multinomial probability from logarithms
    (`lgamma`, `log`, `exp`), the reference multiplies it out. Both are correct to rounding."""
    n_species = len(data.ranges.species_names)
    fast = coevaporation.coevaporation_analysis(data.species_index, data.mult, data.event, n_species, m)
    ref = reference.coevaporation.coevaporation_analysis(data.species_index, data.mult, data.event, n_species, m)
    assert ref["observed"].sum() > 0
    for name, expected in ref.items():
        np.testing.assert_allclose(getattr(fast, name), expected, rtol=1e-9, atol=1e-12, err_msg=name)


@pytest.mark.parametrize("m", [2, 3])
def test_coevaporation(data, m):
    check_coevaporation(data, m)


# --- succession ---------------------------------------------------------------------------------


def check_succession(data, min_singles):
    """Same seed, same draws: order control, partner control and bootstrap are those of the fast version.

    Not required to be bit-identical: the fast version sums per bootstrap block first and forms
    the replicates by one matrix product, the reference sums over the pairs of each replicate.
    Same terms in another order. Measured, every number is identical on both datasets: the gaps
    are float32 values, and float64 sums of those are exact in any order while they are of
    similar size. The tolerance is for data where they are not; an excess is a difference of two
    nearly equal numbers, hence the absolute tolerance next to the relative one.
    """
    settings = {"min_singles": min_singles, "window": 200, "block": 500, "n_controls": 3, "partner_window": 300, "n_bootstrap": 40, "seed": 4}
    arrays = (data.species_index, data.ranges.species_names, data.event, data.pslep, data.det_x, data.det_y)
    fast = succession.successor_matrix(*arrays, **settings)
    ref = reference.succession.successor_matrix(*arrays, **settings)
    assert ref["class_names"] == fast.class_names
    assert len(fast.class_names) >= 3
    for name in succession.QUANTITIES:
        for part in ("value", "control", "excess", "err", "z"):
            actual, expected = getattr(getattr(fast, name), part), ref[name][part]
            assert np.isfinite(expected).any(), (name, part)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=f"{name}.{part}")


def test_succession(data):
    check_succession(data, min_singles=200)


# --- field from charge state ratios -------------------------------------------------------------


def _charge_state_pair(data):
    """The Al 3+/2+ pair of a measured range file; on the synthetic ranges, range 0 over range 1."""
    if data.ranges.species_names[0] == "A":
        return ChargeStatePair("Al", 2, (27,), low_ranges=(1,), high_ranges=(0,))
    return next(pair for pair in charge_state_pairs(data.ranges) if pair.element == "Al")


def check_field(data, sequence_bins=3):
    ranges, pair = data.ranges, _charge_state_pair(data)
    coefficients = csr_coefficients_for(pair.element, pair.n_low)
    bin_size = float(np.ptp(data.det_x)) / 5.0
    fast_map = field.field_map(
        data.m_n, data.event, data.det_x, data.det_y, ranges, pair, bin_size, sequence_bins, min_counts=20
    )
    ref = reference.field.field_map(
        data.m_n, data.event, data.det_x, data.det_y, ranges.range_lower, ranges.range_upper,
        pair.high_ranges, pair.low_ranges, coefficients.a, coefficients.b, bin_size, sequence_bins, min_counts=20,
    )  # fmt: skip
    assert np.isfinite(ref["field_err"]).sum() > 5
    np.testing.assert_array_equal(fast_map.x_edges, ref.pop("x_edges"))
    np.testing.assert_array_equal(fast_map.y_edges, ref.pop("y_edges"))
    for name, expected in ref.items():
        actual = fast_map.grid(getattr(fast_map.result, name))
        if name in ("csr_err", "log10_csr_err", "field_err"):  # errors over events, see ERRORS_OVER_EVENTS
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=0, equal_nan=True, err_msg=name)
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=name)


def test_field(data):
    check_field(data)
    check_field(data, sequence_bins=1)


# --- interface analysis -------------------------------------------------------------------------


def check_interface(data):
    """Field -> smoothed -> crossings -> plane -> proxigrams, each step against the fast version on
    the fast version's input, so one deviation does not hide behind another."""
    x, y, z, species, event = data.x, data.y, data.z, data.species_index, data.event
    bin_size = float(np.ptp(x)) / 8.0
    target = [0]

    fast_volume = interface.concentration_volume(x, y, z, species, target, bin_size, min_counts=3)
    assert_same(fast_volume, reference.interface.concentration_volume(x, y, z, species, target, bin_size, min_counts=3))

    # Not bit-identical: SciPy's Gaussian filter and the convolution of the reference add the
    # same weighted voxels in a different order.
    fast_smooth = interface.smooth_volume(fast_volume.concentration, 1.5 * bin_size, bin_size)
    ref_smooth = reference.interface.smooth_volume(fast_volume.concentration, 1.5 * bin_size, bin_size)
    assert np.isfinite(ref_smooth).sum() > 50
    np.testing.assert_allclose(fast_smooth, ref_smooth, rtol=1e-9, atol=1e-12, equal_nan=True)

    edges = (fast_volume.x_edges, fast_volume.y_edges, fast_volume.z_edges)
    level = float(np.nanmedian(fast_smooth))
    fast_points, _ = interface.isosurface_points(fast_smooth, *edges, level)
    ref_points = reference.interface.isosurface_points(fast_smooth, *edges, level)
    assert len(ref_points) > 10
    np.testing.assert_array_equal(fast_points, ref_points)

    towards = np.array([x.mean(), y.mean(), z.max()])
    fast_plane = interface.fit_plane(fast_points, orient_towards=towards)
    ref_plane = reference.interface.fit_plane(fast_points, orient_towards=towards)
    assert_same(fast_plane, ref_plane)

    ranged = species >= 0
    assert_same(
        interface.concentration_proxigram(x, y, z, species, target, fast_plane, event=event),
        reference.interface.proxigram(x[ranged], y[ranged], z[ranged], event[ranged], np.isin(species[ranged], target), ref_plane),
        close=ERRORS_OVER_EVENTS,
    )
    assert_same(
        multiplicity.multiplicity_proxigram(x, y, z, data.mult, fast_plane, event=event),
        reference.interface.proxigram(x, y, z, event, data.mult > 1, ref_plane),
        close=ERRORS_OVER_EVENTS,
    )


def test_interface(data):
    check_interface(data)


# --- counter-checks: an error built into a reference makes its comparison fail ------------------


def test_counter_check_saxey_bin_shifted_by_one(synthetic, monkeypatch):
    original = reference.saxey.mass_bin

    def shifted(mass, mass_range, n_bins):
        index, on_axis = original(mass, mass_range, n_bins)
        return np.minimum(index + 1, n_bins - 1), on_axis

    monkeypatch.setattr(reference.saxey, "mass_bin", shifted)
    with pytest.raises(AssertionError):
        check_saxey_histogram(synthetic)


def test_counter_check_control_partner_outside_the_window(synthetic, monkeypatch):
    """A window one event too wide changes the draws, and with them both controls."""
    original = reference.pairs.draw_partner_events
    monkeypatch.setattr(
        reference.pairs, "draw_partner_events", lambda event_size, window, rng: original(event_size, window + 1, rng)
    )
    with pytest.raises(AssertionError):
        check_saxey_significance(synthetic)
    with pytest.raises(AssertionError):
        check_pair_correlation(synthetic)


def test_counter_check_distance_without_the_square_root(synthetic, monkeypatch):
    monkeypatch.setattr(
        reference.pair_correlation,
        "detector_distance",
        lambda det_x, det_y, a, b: (det_x[a] - det_x[b]) ** 2 + (det_y[a] - det_y[b]) ** 2,
    )
    with pytest.raises(AssertionError):
        check_pair_correlation(synthetic)
    with pytest.raises(AssertionError):
        check_multiples_vs_successive_singles(synthetic)


def test_counter_check_error_over_ions_instead_of_events(synthetic, monkeypatch):
    """The binomial error over ions, the mistake methods 4.1 is about, is caught everywhere."""

    def over_ions(event, numerator, denominator=None, bin_index=None, n_bins=1):
        p = np.mean(numerator)
        return np.full(n_bins, p), np.full(n_bins, np.sqrt(p * (1 - p) / len(event)))

    for module in (reference.multiplicity, reference.composition, reference.correlation_histogram, reference.pme_volume):
        monkeypatch.setattr(module, "ratio_over_events", over_ions)
    with pytest.raises(AssertionError):
        check_multiplicity_statistics(synthetic)
    with pytest.raises(AssertionError):
        check_composition(synthetic)
    with pytest.raises(AssertionError):
        check_pme_over_a_quantity(synthetic, "pslep")
    with pytest.raises(AssertionError):
        check_pme_volume(synthetic)


def test_counter_check_response_matrix_without_the_binomial_coefficient(synthetic, monkeypatch):
    def without_coefficient(n_max, efficiency):
        k, n = np.meshgrid(np.arange(1, n_max + 1), np.arange(1, n_max + 1), indexing="ij")
        return np.where(n >= k, efficiency**k * (1.0 - efficiency) ** (n - k), 0.0)

    monkeypatch.setattr(reference.multiplicity, "response_matrix", without_coefficient)
    with pytest.raises(AssertionError):
        check_efficiency_correction(synthetic, 0.8)


def test_counter_check_efficiency_correction_count_errors_without_the_covariance(synthetic, monkeypatch):
    """Errors of the corrected counts taken as sqrt(corrected count), as if they were counted
    directly, instead of propagated through the inversion: caught."""
    original = reference.multiplicity.correct_multiplicity_for_efficiency

    def naive(*args, **kwargs):
        result = original(*args, **kwargs)
        result["event_counts_err"] = np.sqrt(np.abs(result["event_counts"]))
        return result

    monkeypatch.setattr(reference.multiplicity, "correct_multiplicity_for_efficiency", naive)
    with pytest.raises(AssertionError):
        check_efficiency_correction(synthetic, 0.8)


def test_counter_check_split_events_control_from_any_block(synthetic, monkeypatch):
    """A reference whose shuffled control takes the partner from the whole measurement instead of
    the same block of events: caught."""
    original = reference.split_events.split_event_diagnosis

    def one_block_control(tof, event, pslep, classes, **settings):
        result = original(tof, event, pslep, classes, **settings)
        everywhere = original(tof, event, pslep, classes, **{**settings, "n_blocks": 1})
        result["histogram_shuffled"] = everywhere["histogram_shuffled"]
        return result

    monkeypatch.setattr(reference.split_events, "split_event_diagnosis", one_block_control)
    with pytest.raises(AssertionError):
        check_split_events(synthetic)


def test_counter_check_split_events_window_closed_at_its_upper_end(synthetic, monkeypatch):
    """A reference that counts a difference of exactly `window_ns` as within the window: caught on
    data where such differences occur (flight times rounded to whole nanoseconds)."""
    source = inspect.getsource(reference.split_events).replace("0 <= d < window_ns", "0 <= d <= window_ns")
    assert source.count("0 <= d <= window_ns") == 2
    namespace = {}
    exec(compile(source, "<closed window>", "exec"), namespace)  # noqa: S102
    monkeypatch.setattr(reference.split_events, "split_event_diagnosis", namespace["split_event_diagnosis"])
    rounded = SimpleNamespace(tof=np.round(synthetic.tof), event=synthetic.event, pslep=synthetic.pslep)
    with pytest.raises(AssertionError):
        check_split_events(rounded, window_ns=50.0)


def test_counter_check_coevaporation_without_the_number_of_orderings(synthetic, monkeypatch):
    monkeypatch.setattr(reference.coevaporation, "factorial", lambda n: 1)
    with pytest.raises(AssertionError):
        check_coevaporation(synthetic, 2)


def test_counter_check_range_closed_at_its_upper_end(synthetic, monkeypatch):
    """A reference that counts the upper end to the range: the 50 masses on the shared boundary
    are then in two ranges of different species."""
    original = reference.ranging.assign_species
    monkeypatch.setattr(
        reference.ranging,
        "assign_species",
        lambda m_n, lower, upper, species: original(m_n, lower, np.nextafter(upper, np.inf), species),
    )
    with pytest.raises(AssertionError):
        check_ranging(synthetic, synthetic.ranges)


def test_counter_check_succession_gap_of_the_wrong_event(synthetic, monkeypatch):
    """The gap of a pair is the one before its second event; taking the one before the first is caught."""
    original = reference.succession.normalized_gaps
    monkeypatch.setattr(reference.succession, "normalized_gaps", lambda pslep, window: np.roll(original(pslep, window), 1))
    with pytest.raises(AssertionError):
        check_succession(synthetic, min_singles=200)


def test_counter_check_succession_partner_may_be_the_real_successor(synthetic, monkeypatch):
    """One try instead of six changes which pairs find a partner, and with it the distance control."""
    monkeypatch.setattr(reference.succession, "TRIES", 1)
    with pytest.raises(AssertionError):
        check_succession(synthetic, min_singles=200)


def test_counter_check_field_with_the_ratio_upside_down(synthetic, monkeypatch):
    original = reference.field.charge_state_ratio

    def upside_down(m_n, event, lower, upper, high_ranges, low_ranges, *args):
        return original(m_n, event, lower, upper, low_ranges, high_ranges, *args)

    monkeypatch.setattr(reference.field, "charge_state_ratio", upside_down)
    with pytest.raises(AssertionError):
        check_field(synthetic)


def test_counter_check_field_with_another_exponent(synthetic, monkeypatch):
    monkeypatch.setattr(reference.field, "field_from_csr", lambda csr, a, b: a * (1.0 - b / (csr**0.5 + b + 0.256)))
    with pytest.raises(AssertionError):
        check_field(synthetic)


def test_counter_check_smoothing_that_counts_empty_voxels_as_zero(synthetic, monkeypatch):
    original = reference.interface.gaussian_blur
    monkeypatch.setattr(
        reference.interface, "gaussian_blur", lambda volume, sigma: np.ones_like(volume) if volume.max() == 1 else original(volume, sigma)
    )
    with pytest.raises(AssertionError):
        check_interface(synthetic)


def test_counter_check_plane_normal_along_the_largest_spread(synthetic, monkeypatch):
    original = reference.interface.fit_plane

    def first_direction_instead_of_last(points, orient_towards=None):
        plane = original(points, orient_towards)
        plane["normal"] = np.linalg.svd(points - plane["centroid"], full_matrices=False)[2][0]
        return plane

    monkeypatch.setattr(reference.interface, "fit_plane", first_direction_instead_of_last)
    with pytest.raises(AssertionError):
        check_interface(synthetic)


def test_counter_check_dead_time_with_the_time_difference_the_other_way_round(synthetic, monkeypatch):
    original = reference.dead_time.dead_time_histogram

    def earlier_minus_later(det_x, det_y, tof, i, j, *args, **kwargs):
        return original(det_x, det_y, tof, j, i, *args, **kwargs)

    monkeypatch.setattr(reference.dead_time, "dead_time_histogram", earlier_minus_later)
    with pytest.raises(AssertionError):
        check_dead_time(synthetic)
