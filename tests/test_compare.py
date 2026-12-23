"""Meta analysis, the analysis part (issue #114, `lime_apt.analysis.compare`).

The extraction is the prototype's (`studies/issue114_meta/meta.py`, whose tests in
`test_issue114_meta.py` count the synthetic dataset by hand) and gives its results bit for bit;
the prototype in turn gave the maps and means the views export, bit for bit, on a real series (study
report of #114). What changed on the way into the core, and is tested here: the weighted fit scales
its covariance by chi²/dof, the adjusted R², q with the sign of p1 and the curvature apart, the
efficiency-corrected PME, and the quantities of a plot.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest
from test_issue114_meta import (
    AL_HIGH,
    HAND,
    RRNG,
    UNRANGED,
    _dataset,
    meta,
    read_rrng_text,
)

from lime_apt.analysis import compare
from lime_apt.analysis.composition import atomic_composition
from lime_apt.analysis.field import field_from_csr
from lime_apt.analysis.multiplicity import (
    correct_multiplicity_for_efficiency,
    multiplicity_statistics,
)
from lime_apt.core.pairs import Cancelled
from lime_apt.core.projection import Projection
from lime_apt.io.field_coefficients import csr_coefficients_for
from lime_apt.io.rrng import assign_species

SETTINGS = compare.ExtractionSettings(pixel_size=10.0)


@pytest.fixture
def data(tmp_path):
    return _dataset(tmp_path)


@pytest.fixture
def extracted(data):
    return compare.extract(*data, SETTINGS)


# -- extraction -----------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_extraction_is_bit_identical_to_the_prototype(tmp_path, seed):
    epos, ranges = _dataset(tmp_path, seed=seed)
    core = compare.extract(epos, ranges, SETTINGS)
    proto = meta.extract(epos, ranges, meta.ExtractionSettings(meta.PairChoice("Al", 1), pixel_size=10.0))
    # the prototype's one pair is the result's only field (#125: the field of every pair, here one)
    assert list(core.fields) == ["Al:1"]
    kept = core.fields["Al:1"]
    assert core.means == {k: v for k, v in proto.means.items() if k not in compare.FIELD_KEYS}
    assert kept.means == {k: proto.means[k] for k in compare.FIELD_KEYS}
    assert core.composition == proto.composition
    for name in compare.LocalMaps.ARRAYS:
        a, b = getattr(core.maps, name), getattr(proto.maps, name)
        assert a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True), name
    for new, old in (("high", "field_high"), ("low", "field_low"), ("field", "field"), ("field_err", "field_err")):
        a, b = getattr(kept, new), getattr(proto.maps, old)
        assert a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True), new
    assert kept.pair == proto.settings["pair"] and kept.requested is None
    # the time; the prototype records no request; the pair: above; the projection as key (#126): below
    drop = ("extracted", "requested", "pair", "projection_view", "projection_theta")
    assert {k: v for k, v in core.settings.items() if k not in drop} == {k: v for k, v in proto.settings.items() if k not in drop}
    assert core.settings["requested"] == SETTINGS.to_json()
    assert (core.settings["projection_view"], core.settings["projection_theta"]) == ("top", 0.0)


def test_the_means_and_maps_are_the_hand_counts(extracted):
    a, b = HAND["A"], HAND["B"]
    assert extracted.means["pme"] == pytest.approx((a["multi"] + b["multi"]) / 800)
    assert extracted.means["pmi"] == pytest.approx(60 / 750)
    c = csr_coefficients_for("Al", 1)
    assert extracted.fields["Al:1"].means["field"] == pytest.approx(float(field_from_csr(np.array([0.15]), c.a, c.b)[0]))
    for k, key in enumerate("AB"):
        assert extracted.maps.n_ions[k, 0] == HAND[key]["ions"] and extracted.fields["Al:1"].low[k, 0] == HAND[key]["low"]


def test_the_multiplicity_distribution_is_kept_and_rebuilds_the_statistics(data, extracted):
    epos, _ = data
    stats = multiplicity_statistics(epos.mult, epos.event)
    rebuilt = extracted.statistics()
    for name in ("multiplicities", "ion_counts", "ion_counts_err", "event_counts", "event_counts_err", "ion_fraction", "event_fraction"):
        np.testing.assert_array_equal(getattr(rebuilt, name), getattr(stats, name), err_msg=name)
    assert (rebuilt.pme, rebuilt.pme_err, rebuilt.n_ions, rebuilt.n_events) == (stats.pme, stats.pme_err, stats.n_ions, stats.n_events)


def test_the_corrected_pme_is_that_of_the_multiplicity_view(data, extracted):
    epos, _ = data
    expected = correct_multiplicity_for_efficiency(multiplicity_statistics(epos.mult, epos.event), 0.8, 0.02)
    assert compare.corrected_pme(extracted, 0.8, 0.02) == (expected.pme, expected.pme_err)
    assert compare.mean_value(extracted, {"efficiency": 0.8, "efficiency_err": 0.02}, "pme_corrected") == (expected.pme, expected.pme_err)
    assert np.isnan(compare.mean_value(extracted, {}, "pme_corrected")[0])
    assert np.isnan(compare.mean_value(extracted, {"efficiency": 1.5}, "pme_corrected")[0])


def test_a_cancelled_extraction_raises_and_a_pair_the_range_file_lacks_has_no_field(data, tmp_path):
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        compare.extract(*data, SETTINGS, cancel=cancel)
    result = compare.extract(*data, SETTINGS)
    assert "Al:2" not in result.fields and np.isnan(compare.mean_value(result, {}, "field", "Al:2")[0])
    epos, _ = data
    no_pair = read_rrng_text(RRNG.replace("Range1=13.3000 13.7000 Vol:0.01661 Al:1 Color:FF0000\n", "").replace("Number=3", "Number=2"))
    without = compare.extract(epos, no_pair, SETTINGS)  # no Al2+ range: no pair at all
    assert without.fields == {} and without.means["pme"] == result.means["pme"]


def test_progress_names_every_step_in_order(data):
    seen = []
    compare.extract(*data, SETTINGS, progress=seen.append)
    assert tuple(seen) == compare.STEPS


def test_the_isotope_helpers_moved_to_the_core_are_those_of_the_field_view():
    from lime_apt.analysis import charge_states
    from lime_apt.app import _field_selection

    assert _field_selection.restrict_pair is charge_states.restrict_pair
    assert _field_selection.suggested_isotopes is charge_states.suggested_isotopes
    pair = compare.resolve_pair(read_rrng_text(RRNG), compare.PairChoice("Al", 1))
    assert pair.isotopes == (27,)
    assert compare.pair_key("Al", 1) == "Al:1" and compare.split_key("Al:1") == ("Al", 1)
    assert compare.pair_label("Sb:2") == "Sb +++/++" == compare.PairChoice("Sb", 2).label


# -- values ---------------------------------------------------------------------------------------


def test_mean_values_of_results_metadata_and_composition(extracted):
    meta_data = {"laser_energy_pJ": "30", "pulse_rate_kHz": None}
    assert compare.mean_value(extracted, meta_data, "laser_energy_pJ")[0] == 30.0
    assert np.isnan(compare.mean_value(extracted, meta_data, "pulse_rate_kHz")[0])
    assert compare.mean_value(extracted, {}, "pme") == (extracted.means["pme"], extracted.means["pme_err"])
    assert compare.mean_value(extracted, {}, "composition:O") == extracted.composition["O"]
    assert np.isnan(compare.mean_value(None, {}, "pme")[0])
    o = compare.quantity("composition:O")
    assert (o.name, o.unit, o.factor, o.local) == ("O atom fraction (decomposed)", "at.%", 100.0, True)
    atom = compare.QUANTITIES["atom_fraction"]  # chosen in a plot with an element (issue #126)
    assert atom.label == "Atom fraction (decomposed) (at.%)" and atom.local and atom.per_element
    assert compare.element_key("atom_fraction", "O") == "composition:O" and compare.element_key("pme", "O") == "pme"
    assert np.isnan(compare.mean_value(extracted, {}, "atom_fraction")[0])  # which element?
    assert compare.quantity("field").label == "Field (V/nm)" and compare.quantity("field").local


def test_local_values_and_points_follow_the_minimum_occupancies(extracted):
    pme = compare.local_values(extracted, "pme", compare.MinCounts(pme=400))
    assert pme[0, 0] == pytest.approx(40 / 420) and np.isnan(pme[1, 0])
    x, y = compare.local_points(extracted, "field", "pmi", compare.MinCounts(field=345, pmi=1), "Al:1")
    assert x.size == 1 and y[0] == pytest.approx(20 / 370)
    assert compare.local_points(extracted, "field", "pmi", compare.MinCounts(field=345, pmi=1))[0].size == 0  # which pair?
    assert compare.local_values(extracted, "pme_corrected", compare.MinCounts()) is None


def test_a_pixel_without_the_higher_charge_state_has_no_local_field(data):
    epos, ranges = data
    m_n = np.array(epos.m_n)
    m_n[(m_n == np.float32(AL_HIGH)) & (np.asarray(epos.x) > 10.5)] = UNRANGED
    epos.m_n = m_n
    result = compare.extract(epos, ranges, SETTINGS)
    assert np.isnan(compare.local_values(result, "field", compare.MinCounts(field=1), "Al:1")[1, 0])


# -- atom fractions of the decomposed composition (issue #126) --------------------------------------


def test_the_mean_atom_fractions_are_the_composition_tabs_bit_for_bit(data, extracted):
    """The Composition tab's worker: `assign_species(..., on_overlap="mark")` of all ions at once,
    then `atomic_composition`; the extraction assigns in int16 blocks."""
    epos, ranges = data
    atoms = atomic_composition(assign_species(epos.m_n, ranges, on_overlap="mark"), ranges.species_composition, event=epos.event)
    assert list(extracted.composition) == atoms.element_names == ["Al", "O"]
    for k, element in enumerate(atoms.element_names):
        assert extracted.composition[element] == (atoms.atom_fraction[k], atoms.atom_fraction_err[k])
        assert compare.mean_value(extracted, {}, f"composition:{element}") == extracted.composition[element]


def test_the_local_atom_fractions_are_the_hand_counts_and_add_up_to_the_whole_measurement(data, extracted):
    """Pixel A: 300 Al+, 30 Al2+, 20 x (Al+, AlO+): 370 Al and 20 O atoms of 370 ranged ions; pixel
    B: 200 Al+, 60 Al2+, 40 x (Al+, Al+, AlO+): 380 Al and 40 O of 380 ranged ions."""
    epos, ranges = data
    maps = extracted.maps
    assert maps.elements == ("Al", "O") and maps.atoms.shape == (2, *maps.shape) and maps.atoms.dtype == np.int64
    np.testing.assert_array_equal(maps.atoms[:, :, 0], [[370, 380], [20, 40]])
    al = compare.local_values(extracted, "composition:Al", compare.MinCounts(composition=1))
    assert al[0, 0] == 370 / 390 and al[1, 0] == 380 / 420
    o = compare.local_values(extracted, "composition:O", compare.MinCounts(composition=375))  # ranged ions: 370, 380
    assert np.isnan(o[0, 0]) and o[1, 0] == 40 / 420
    assert np.all(np.isnan(compare.local_values(extracted, "composition:Fe", compare.MinCounts(composition=1))))
    atoms = atomic_composition(assign_species(epos.m_n, ranges, on_overlap="mark"), ranges.species_composition, event=epos.event)
    np.testing.assert_array_equal(maps.atoms.sum(axis=(1, 2)), atoms.atom_counts)
    x, y = compare.local_points(extracted, "composition:Al", "pme", compare.MinCounts(pme=1, composition=1))
    assert x.tolist() == [370 / 390, 380 / 420] and y.tolist() == [40 / 420, 120 / 380]


def test_local_atom_fractions_are_those_of_the_reference(extracted):
    from lime_apt.reference import compare as reference

    maps = extracted.maps
    total = maps.atoms.sum(axis=0)
    for minimum in (1, 375, 500):
        for k, element in enumerate(maps.elements):
            expected = np.where(maps.n_ranged >= minimum, reference.local_fraction(maps.atoms[k], total, 1), np.nan)
            got = compare.local_values(extracted, f"composition:{element}", compare.MinCounts(composition=minimum))
            np.testing.assert_array_equal(got, expected)


# -- the projection of the local values (issue #126) ------------------------------------------------


@pytest.mark.parametrize("theta", [0.0, 37.0, 90.0])
def test_a_side_projection_puts_every_local_count_on_the_pixels_of_that_side_view(data, theta):
    """Every local count on the pixels of the side view at theta, from the functions the Field tab
    (`field_projection_map`) and the 3D volume tab's 2D map (`multiplicity_map_counts`,
    `molecular_ion_map_counts`) call for it; the means do not depend on the projection."""
    from lime_apt.analysis.field import field_projection_map
    from lime_apt.analysis.multiplicity import (
        molecular_ion_map_counts,
        multiplicity_map_counts,
        projection_edges,
    )

    epos, ranges = data
    projection = Projection("side", theta)
    result = compare.extract(epos, ranges, compare.ExtractionSettings(10.0, projection=projection))
    edges = projection_edges(epos.x, epos.y, epos.z, 10.0, projection)
    np.testing.assert_array_equal(result.maps.h_edges, edges[0])
    np.testing.assert_array_equal(result.maps.v_edges, edges[1])
    counts = multiplicity_map_counts(epos.x, epos.y, epos.z, epos.mult, 10.0, projection, edges=edges)
    np.testing.assert_array_equal(result.maps.n_ions, counts.count_map)
    np.testing.assert_array_equal(result.maps.n_multi, counts.multi_map)
    species = assign_species(epos.m_n, ranges, on_overlap="mark")
    pmi = molecular_ion_map_counts(epos.x, epos.y, epos.z, species, ranges.n_atoms, 10.0, projection, edges=edges)
    np.testing.assert_array_equal(result.maps.n_ranged, pmi.count_map)
    np.testing.assert_array_equal(result.maps.n_molecular, pmi.multi_map)
    pair = compare.resolve_pair(ranges, compare.PairChoice("Al", 1))
    local = field_projection_map(epos.m_n, epos.event, epos.x, epos.y, epos.z, ranges, pair, projection, 10.0, 0, edges=edges)
    for name in ("high", "low", "field", "field_err"):
        got, expected = getattr(result.fields["Al:1"], name), local.grid(getattr(local.result, name))
        assert np.array_equal(got, expected, equal_nan=True), name
    top = compare.extract(epos, ranges, SETTINGS)
    assert result.means == top.means and result.composition == top.composition
    assert result.fields["Al:1"].means == top.fields["Al:1"].means
    assert result.maps.atoms.sum() == top.maps.atoms.sum() and result.maps.n_ions.sum() == top.maps.n_ions.sum()
    assert result.settings["projection"] == projection.describe()
    assert (result.settings["projection_view"], result.settings["projection_theta"]) == ("side", theta)


# -- fits -----------------------------------------------------------------------------------------


def _noisy(seed=3, n=12):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(12.0, 28.0, n))
    sigma = rng.uniform(0.005, 0.02, n)
    return x, 0.9 - 0.05 * x + 1.1e-3 * x**2 + rng.normal(0.0, sigma), sigma


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_both_fits_have_the_coefficients_and_covariance_of_curve_fit_without_absolute_sigma(degree):
    optimize = pytest.importorskip("scipy.optimize")
    x, y, sigma = _noisy()

    def model(x, *p):
        return sum(pk * x**k for k, pk in enumerate(p))

    tight = {"ftol": 1e-15, "xtol": 1e-15, "gtol": 1e-15}
    for kwargs, weights in (({}, np.ones_like(x)), ({"sigma": sigma}, 1 / sigma)):
        p, cov = optimize.curve_fit(model, x, y, p0=np.ones(degree + 1), **kwargs, **tight)
        fit = compare.poly_fit(x, y, degree, sigma=kwargs.get("sigma"))
        np.testing.assert_allclose(fit.coefficients, np.polyfit(x, y, degree, w=weights)[::-1], rtol=1e-9)
        np.testing.assert_allclose(fit.coefficients, p, rtol=1e-5)
        np.testing.assert_allclose(fit.covariance, cov, rtol=1e-5)
        assert fit.reduced_chi2 == pytest.approx(np.sum((weights * (y - fit(x))) ** 2) / (x.size - degree - 1))


# Well-conditioned data: the fit in the centred variable (#114) gives the fit solved in x itself (the
# prototype's and LIME's up to then, QR on scaled columns) to rounding. Measured on these seeds,
# weighted and not: at most 2.0e-12 relative for the coefficients (the cubic's), 7.5e-14 for the
# covariance, 1.2e-15 absolute for R² and 1.2e-15 relative for q.
FIT_RTOL = 1e-10
R2_ATOL = 1e-13


@pytest.mark.parametrize("seed", [3, 4, 5, 6, 7])
def test_on_well_conditioned_data_the_fit_is_the_one_solved_in_x_to_rounding(seed):
    x, y, sigma = _noisy(seed=seed)
    for degree in (1, 2, 3):
        core, proto = compare.poly_fit(x, y, degree), meta.poly_fit(x, y, degree)
        np.testing.assert_allclose(core.coefficients, proto.coefficients, rtol=FIT_RTOL)
        np.testing.assert_allclose(core.covariance, proto.covariance, rtol=FIT_RTOL)
        assert core.r2 == pytest.approx(proto.r2, abs=R2_ATOL)
        np.testing.assert_allclose(core(x), proto(x), rtol=FIT_RTOL)
    lin, quad = compare.poly_fit(x, y, 1), compare.poly_fit(x, y, 2)
    old_lin, old_quad = meta.poly_fit(x, y, 1), meta.poly_fit(x, y, 2)
    old_q = (old_quad.r2 / old_lin.r2 - 1) * np.sign(old_quad.coefficients[2])  # the sign of p2 since #128
    assert compare.q_value(lin, quad) == pytest.approx(old_q, rel=FIT_RTOL)
    # weighted, the prototype took the errors as absolute; the core scales by chi2/dof
    core, proto = compare.poly_fit(x, y, 2, sigma=sigma), meta.poly_fit(x, y, 2, sigma=sigma)
    np.testing.assert_allclose(core.coefficients, proto.coefficients, rtol=FIT_RTOL)
    np.testing.assert_allclose(core.covariance, proto.covariance * core.reduced_chi2, rtol=FIT_RTOL)


def _exact_least_squares(x, y, degree):
    """Coefficients and R² of the least-squares polynomial in exact rational arithmetic (the normal
    equations solved by Gauss-Jordan on `Fraction`s of the float inputs)."""
    from fractions import Fraction

    rows = [[Fraction(float(v)) ** k for k in range(degree + 1)] for v in x]
    ys = [Fraction(float(v)) for v in y]
    size = degree + 1
    a = [[sum(r[i] * r[j] for r in rows) for j in range(size)] for i in range(size)]
    b = [sum(r[i] * v for r, v in zip(rows, ys, strict=True)) for i in range(size)]
    for i in range(size):
        for j in range(size):
            if j != i:
                f = a[j][i] / a[i][i]
                a[j] = [aj - f * ai for aj, ai in zip(a[j], a[i], strict=True)]
                b[j] -= f * b[i]
    p = [b[i] / a[i][i] for i in range(size)]
    residuals = [v - sum(pk * r[k] for k, pk in enumerate(p)) for r, v in zip(rows, ys, strict=True)]
    mean = sum(ys) / len(ys)
    r2 = 1 - sum(e * e for e in residuals) / sum((v - mean) ** 2 for v in ys)
    return np.array([float(v) for v in p]), float(r2)


def test_x_close_together_far_from_zero_still_give_the_least_squares_curve():
    """Field values of 23.6673 ± 2e-8 V/nm: solved in x, the quadratic lost its minimum (R² below
    the straight line's, coefficients off by 100 %); in the centred variable it is the exact
    least-squares solution. Its coefficients in x are large -- p2 ~ 3e14 per (V/nm)² -- because x
    hardly varies, not by error: they are the exact ones."""
    u = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    x = 23.6673 + 1e-8 * u
    y = 4.97 - 0.1 * u + 0.03 * u**2 + np.array([0.004, -0.006, 0.002, 0.005, -0.003])
    lin, quad = compare.poly_fit(x, y, 1), compare.poly_fit(x, y, 2)
    assert quad.r2 >= lin.r2
    for fit in (lin, quad):
        exact, exact_r2 = _exact_least_squares(x, y, fit.degree)
        np.testing.assert_allclose(fit.coefficients, exact, rtol=1e-9)
        assert fit.r2 == pytest.approx(exact_r2, abs=1e-12)
    curve = 4.97 - 0.1 * u + 0.03 * u**2
    assert np.max(np.abs(quad(x) - curve)) < 0.01  # the curve through the data, evaluated stably
    # q with the sign of the curvature (#128): positive, the parabola bends up. p1 in x, the slope at
    # x = 0 far outside the data, is negative here, and gave q the opposite sign before.
    exact_p1, exact_p2 = _exact_least_squares(x, y, 2)[0][1:3]
    assert exact_p1 < 0 < exact_p2 and compare.q_value(lin, quad) == pytest.approx(quad.r2 / lin.r2 - 1.0)


def test_a_fit_that_is_not_determined_says_why():
    """All x the same (the field of five synthetic measurements with the same Al counts, "Fit 1" of
    the report on #126: R² -7.8e33 before): no straight line and no quadratic; too few points for a
    cubic."""
    x = np.full(5, 23.6673101017102)
    y = np.array([0.04971002485501243, 0.04850444624090541, 0.0473559589581689, 0.04626060138781804, 0.0452147701582517])
    for degree in (1, 2):
        with pytest.raises(ValueError, match="different values"):
            compare.poly_fit(x, y, degree)
    with pytest.raises(ValueError, match="at least 4 points, 3 given"):
        compare.poly_fit(x[:3], y[:3], 3)
    two = np.array([23.6, 23.6, 23.6, 23.7, 23.7])  # two values of x: a line, no quadratic
    assert compare.poly_fit(two, y, 1).r2 > 0
    with pytest.raises(ValueError, match="have 2"):
        compare.poly_fit(two, y, 2)


def test_adjusted_r2_and_a_fit_through_its_points():
    x, y, _ = _noisy(n=6)
    fit = compare.poly_fit(x, y, 2)
    assert fit.r2_adjusted == pytest.approx(1 - (1 - fit.r2) * 5 / 3)
    exact = compare.poly_fit(x[:4], y[:4], 3)
    assert exact.through_points and exact.dof == 0 and np.isnan(exact.r2_adjusted) and np.all(np.isnan(exact.errors))
    with pytest.raises(ValueError, match="points"):
        compare.poly_fit(x[:3], y[:3], 3)


def test_q_has_the_sign_of_the_curvature_which_is_also_given_apart():
    x = np.linspace(0.0, 10.0, 11)
    y = 1.0 + 0.5 * x - 0.08 * x**2
    lin, quad = compare.poly_fit(x, y, 1), compare.poly_fit(x, y, 2)
    gain = quad.r2 / lin.r2 - 1
    assert compare.q_value(lin, quad) == pytest.approx(-gain)  # p2 = -0.08 < 0 (p1 = 0.5 > 0: + before #128)
    assert compare.curvature_sign(quad) == -1.0
    # the script's form with a > 0: sign(b) = sign(a * b) = sign(p1)
    a, b, c, d = 2.0, 0.25, -0.04, 1.0
    assert np.sign(b) == np.sign(quad.coefficients[1]) and quad.coefficients[1] == pytest.approx(a * b)
    assert quad.coefficients[2] == pytest.approx(a * c) and quad.coefficients[0] == pytest.approx(d)
    three = compare.poly_fit(x[:3], y[:3], 2)  # through its points: no q
    assert np.isnan(compare.q_value(compare.poly_fit(x[:3], y[:3], 1), three)) and np.isnan(compare.curvature_sign(three))
    flat = (x - 5.0) ** 2
    assert np.isnan(compare.q_value(compare.poly_fit(x, flat, 1), compare.poly_fit(x, flat, 2)))


def test_settings_round_trip_through_json_also_those_of_version_1():
    settings = compare.ExtractionSettings(2.5, isotopes=(("Sb:1", (121,)),))
    assert compare.ExtractionSettings.from_json(settings.to_json()) == settings
    side = compare.ExtractionSettings(2.5, projection=Projection("side", 37.0))
    assert compare.ExtractionSettings.from_json(side.to_json()) == side
    assert side.to_json()["projection"] == {"view": "side", "theta": 37.0}
    assert side.with_isotopes("Sb:1", (121,)).projection == side.projection
    assert compare.ExtractionSettings().projection == Projection()  # the top view, as before #126
    assert settings.isotopes_for("Sb:1") == (121,) and settings.isotopes_for("Te:1") is None
    assert settings.with_isotopes("Sb:1", None) == compare.ExtractionSettings(2.5)
    assert compare.ExtractionSettings(2.5).with_isotopes("Te:1", [128, 130]).isotopes == (("Te:1", (128, 130)),)
    # #114: one pair; its isotopes, if chosen, become that pair's choice
    old = {"pair": {"element": "Sb", "n_low": 1, "isotopes": [121]}, "pixel_size": 2.5, "tolerance": 0.3}
    assert compare.ExtractionSettings.from_json(old) == compare.ExtractionSettings(2.5, 0.3, (("Sb:1", (121,)),))
    old["pair"]["isotopes"] = None
    assert compare.ExtractionSettings.from_json(old) == compare.ExtractionSettings(2.5, 0.3)
    version_2 = {"pixel_size": 2.5, "tolerance": 0.3, "isotopes": {}}  # no projection: the top view
    assert compare.ExtractionSettings.from_json(version_2).projection == Projection()


# -- the reference (`lime_apt.reference.compare`) ----------------------------------------------


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_the_fits_are_those_of_the_reference(degree, weighted):
    from lime_apt.reference import compare as reference

    x, y, sigma = _noisy(n=9)
    sigma = sigma if weighted else None
    fast, slow = compare.poly_fit(x, y, degree, sigma=sigma), reference.poly_fit(x, y, degree, sigma=sigma)
    np.testing.assert_allclose(fast.coefficients, slow["coefficients"], rtol=1e-7)
    np.testing.assert_allclose(fast.covariance, slow["covariance"], rtol=1e-6)
    assert fast.r2 == pytest.approx(slow["r2"], rel=1e-9) and fast.r2_adjusted == pytest.approx(slow["r2_adjusted"], rel=1e-9)
    assert fast.chi2 == pytest.approx(slow["chi2"], rel=1e-9) and fast.dof == slow["dof"]
    if degree == 2:
        linear = (compare.poly_fit(x, y, 1, sigma=sigma), reference.poly_fit(x, y, 1, sigma=sigma))
        assert compare.q_value(linear[0], fast) == pytest.approx(reference.q_value(linear[1], slow), rel=1e-9)


def test_the_local_values_are_those_of_the_reference(extracted):
    from lime_apt.reference import compare as reference

    maps = extracted.maps
    for minimum in (1, 375, 400, 500):
        counts = compare.MinCounts(pme=minimum, pmi=minimum)
        np.testing.assert_array_equal(compare.local_values(extracted, "pme", counts), reference.local_fraction(maps.n_multi, maps.n_ions, minimum))
        np.testing.assert_array_equal(compare.local_values(extracted, "pmi", counts), reference.local_fraction(maps.n_molecular, maps.n_ranged, minimum))
