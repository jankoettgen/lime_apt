"""Prototype of the comparison of several measurements (issue #114, step 1,
`studies/issue114_meta/meta.py`): extraction of one measurement, the local values on the pixels of
the field map, the fits and the session file.

The extraction is checked on a synthetic dataset small enough to count by hand: two pixels of the
top view, each with a known number of Al+ and Al2+ ions, of ions in multiple events and of AlO+
ions (molecular), and unranged ions in one of them. Every event lies in one pixel. The fits are
checked on exact polynomials, against `scipy.optimize.curve_fit` (the colleague's script uses it,
with the quadratic in the form a*(b*x + c*x**2) + d) and against hand formulas. The study's module
is loaded from its file, as `test_issue109_isosurface.py` loads its study's code.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from lime_apt.analysis.field import field_from_csr
from lime_apt.io.epos import EposData
from lime_apt.io.field_coefficients import csr_coefficients_for
from lime_apt.io.rrng import read_rrng

STUDY = Path(__file__).resolve().parents[1] / "studies" / "issue114_meta"


def _load(name: str):
    key = f"lime_study_issue114_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, STUDY / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


meta = _load("meta")

RRNG = """[Ions]
Number=2
Ion1=Al
Ion2=O
[Ranges]
Number=3
Range1=13.3000 13.7000 Vol:0.01661 Al:1 Color:FF0000
Range2=26.5000 27.5000 Vol:0.01661 Al:1 Color:FF0000
Range3=42.5000 43.5000 Vol:0.02000 Al:1 O:1 Color:00FF00
"""

AL_LOW, AL_HIGH, ALO, UNRANGED = 27.0, 13.5, 43.0, 100.0

# Per pixel: events as lists of masses. Pixel A (x < 10.5 nm) and pixel B (x >= 10.5 nm).
PIXEL_A = [[AL_LOW]] * 300 + [[AL_HIGH]] * 30 + [[AL_LOW, ALO]] * 20 + [[UNRANGED]] * 50
PIXEL_B = [[AL_LOW]] * 200 + [[AL_HIGH]] * 60 + [[AL_LOW, AL_LOW, ALO]] * 40

# Hand counts (see the module docstring): high = Al2+, low = Al+.
HAND = {
    "A": {"high": 30, "low": 320, "ions": 420, "multi": 40, "ranged": 370, "molecular": 20},
    "B": {"high": 60, "low": 280, "ions": 380, "multi": 120, "ranged": 380, "molecular": 40},
}


def _dataset(tmp_path, seed=0):
    """`EposData` of the two pixels (events in random order) and the ranges."""
    rng = np.random.default_rng(seed)
    events = [(0, e) for e in PIXEL_A] + [(1, e) for e in PIXEL_B]
    order = rng.permutation(len(events))
    x, y, z, m_n, mult, event = [], [], [], [], [], []
    for k, index in enumerate(order):
        pixel, masses = events[index]
        for m in masses:
            x.append(rng.uniform(0.5, 9.5) if pixel == 0 else rng.uniform(11.0, 19.5))
            y.append(rng.uniform(1.0, 9.0))
            z.append(rng.uniform(0.0, 50.0))
            m_n.append(m)
            mult.append(len(masses))
            event.append(k)
    # the grid starts at the smallest coordinate: put one ion of pixel A exactly at x = 0.5
    first_a = next(i for i, xi in enumerate(x) if xi < 10.0)
    x[first_a] = 0.5
    f32 = np.float32
    n = len(x)
    data = EposData(
        x=np.asarray(x, f32), y=np.asarray(y, f32), z=np.asarray(z, f32), m_n=np.asarray(m_n, f32),
        tof=np.zeros(n, f32), v_dc=np.zeros(n, f32), v_pulse=np.zeros(n, f32),
        det_x=np.zeros(n, f32), det_y=np.zeros(n, f32), pslep=np.zeros(n, np.uint32), ipp=np.zeros(n, np.uint32),
        mult=np.asarray(mult, np.uint8), event=np.asarray(event, np.int32),
    )  # fmt: skip
    path = tmp_path / "al.rrng"
    path.write_text(RRNG)
    return data, read_rrng(path)


SETTINGS = meta.ExtractionSettings(pair=meta.PairChoice("Al", 1), pixel_size=10.0)


@pytest.fixture
def extracted(tmp_path):
    data, ranges = _dataset(tmp_path)
    return meta.extract(data, ranges, SETTINGS)


# -- extraction -----------------------------------------------------------------------------------


def test_the_means_are_the_hand_counts(extracted):
    a, b = HAND["A"], HAND["B"]
    means = extracted.means
    assert means["n_ions"] == 800 and means["n_events"] == len(PIXEL_A) + len(PIXEL_B)
    assert means["pme"] == pytest.approx((a["multi"] + b["multi"]) / 800)
    assert means["pmi"] == pytest.approx(60 / 750)
    # AlO+ has two atoms: 750 ranged ions carry 810 atoms
    assert means["mean_fragment_size"] == pytest.approx(810 / 750)
    assert extracted.composition["Al"][0] == pytest.approx(750 / 810)
    assert extracted.composition["O"][0] == pytest.approx(60 / 810)
    assert means["n_high"] == 90 and means["n_low"] == 600
    assert means["csr"] == pytest.approx(90 / 600)
    c = csr_coefficients_for("Al", 1)
    assert means["field"] == pytest.approx(float(field_from_csr(np.array([0.15]), c.a, c.b)[0]))
    for name in ("pme_err", "pmi_err", "mean_fragment_size_err", "field_err", "field_err_poisson", "csr_err"):
        assert np.isfinite(means[name]) and means[name] > 0, name


def test_the_local_maps_are_the_hand_counts_per_pixel(extracted):
    maps = extracted.maps
    assert maps.shape == (2, 1)
    np.testing.assert_array_equal(maps.h_edges, [0.5, 10.5, 20.5])
    for k, key in enumerate("AB"):
        hand = HAND[key]
        assert maps.n_ions[k, 0] == hand["ions"] and maps.n_multi[k, 0] == hand["multi"]
        assert maps.n_ranged[k, 0] == hand["ranged"] and maps.n_molecular[k, 0] == hand["molecular"]
        assert maps.field_high[k, 0] == hand["high"] and maps.field_low[k, 0] == hand["low"]
    c = csr_coefficients_for("Al", 1)
    expected = field_from_csr(np.array([30 / 320, 60 / 280]), c.a, c.b)
    np.testing.assert_allclose(maps.field[:, 0], expected, rtol=1e-6)
    assert np.all(maps.field_err[:, 0] > 0)


def test_local_values_follow_the_minimum_occupancy_of_each_quantity(extracted):
    maps = extracted.maps
    # PME: pixel A has 420 ions, B 380; PMI counts only ranged ions (370 and 380)
    pme = meta.local_values(extracted, "pme", meta.MinCounts(pme=400))
    assert pme[0, 0] == pytest.approx(40 / 420) and np.isnan(pme[1, 0])
    pmi = meta.local_values(extracted, "pmi", meta.MinCounts(pmi=375))
    assert np.isnan(pmi[0, 0]) and pmi[1, 0] == pytest.approx(40 / 380)
    # the field counts the ions of both peaks: 350 in A, 340 in B
    field = meta.local_values(extracted, "field", meta.MinCounts(field=345))
    assert field[0, 0] == pytest.approx(maps.field[0, 0]) and np.isnan(field[1, 0])
    assert meta.local_values(extracted, "mean_fragment_size", meta.MinCounts()) is None


def test_local_points_take_the_pixels_valid_for_both_quantities(extracted):
    x, y = meta.local_points(extracted, "field", "pme", meta.MinCounts(field=345, pme=1))
    assert x.size == 1 and y[0] == pytest.approx(40 / 420)
    x, y = meta.local_points(extracted, "field", "pmi", meta.MinCounts(field=1, pmi=1))
    np.testing.assert_allclose(y, [20 / 370, 40 / 380])


def test_a_field_pixel_without_the_higher_charge_state_has_no_value(tmp_path):
    data, ranges = _dataset(tmp_path)
    m_n = np.array(data.m_n)
    m_n[(m_n == np.float32(AL_HIGH)) & (np.asarray(data.x) > 10.5)] = UNRANGED  # no Al2+ left in pixel B
    data.m_n = m_n
    result = meta.extract(data, ranges, SETTINGS)
    assert result.maps.field_high[1, 0] == 0 and np.isnan(result.maps.field[1, 0])
    assert np.isnan(meta.local_values(result, "field", meta.MinCounts(field=1))[1, 0])


def test_the_extraction_is_that_of_the_lime_functions_the_views_call(tmp_path):
    """The mean field is the one-bin `field_map` of the field view's whole measurement, the local
    field `field_projection_map` and the local PME/PMI the counts of the 2D PME map, on the same
    pixels (`projection_edges`)."""
    from lime_apt.analysis.field import field_map, field_projection_map
    from lime_apt.analysis.multiplicity import (
        molecular_ion_map_counts,
        multiplicity_map_counts,
        projection_edges,
    )
    from lime_apt.core.projection import Projection
    from lime_apt.io.rrng import assign_species

    data, ranges = _dataset(tmp_path)
    result = meta.extract(data, ranges, SETTINGS)
    pair = meta.resolve_pair(ranges, SETTINGS.pair)
    zero = np.zeros(data.m_n.size)
    overall = field_map(data.m_n, data.event, zero, zero, ranges, pair, 1000.0, 1, 0).result
    assert result.means["field"] == overall.field[0] and result.means["field_err"] == overall.field_err[0]
    top = Projection()
    edges = projection_edges(data.x, data.y, data.z, 10.0, top)
    local = field_projection_map(data.m_n, data.event, data.x, data.y, data.z, ranges, pair, top, 10.0, 0, edges=edges)
    np.testing.assert_array_equal(result.maps.field.ravel(), local.result.field)
    np.testing.assert_array_equal(result.maps.field_err.ravel(), local.result.field_err)
    counts = multiplicity_map_counts(data.x, data.y, data.z, data.mult, 10.0, top, edges=edges)
    np.testing.assert_array_equal(result.maps.n_multi, counts.multi_map)
    species = assign_species(data.m_n, ranges, on_overlap="mark")
    pmi = molecular_ion_map_counts(data.x, data.y, data.z, species, ranges.n_atoms, 10.0, top, edges=edges)
    np.testing.assert_array_equal(result.maps.n_molecular, pmi.multi_map)


def test_the_pair_is_found_in_each_range_file_by_element_and_charge():
    ranges = read_rrng_text(RRNG)
    pair = meta.resolve_pair(ranges, meta.PairChoice("Al", 1))
    assert pair.element == "Al" and pair.n_low == 1 and pair.isotopes == (27,)
    with pytest.raises(ValueError, match="Al"):
        meta.resolve_pair(ranges, meta.PairChoice("Al", 2))
    with pytest.raises(ValueError, match="isotopes"):
        meta.resolve_pair(ranges, meta.PairChoice("Al", 1, (28,)))


def read_rrng_text(text):
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "r.rrng"
        path.write_text(text)
        return read_rrng(path)


def test_a_cancelled_extraction_raises_cancelled(tmp_path):
    import threading

    from lime_apt.core.pairs import Cancelled

    data, ranges = _dataset(tmp_path)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        meta.extract(data, ranges, SETTINGS, cancel=cancel)


# -- fits -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_an_exact_polynomial_is_recovered_with_r2_one(degree):
    x = np.linspace(10.0, 30.0, 9)
    coefficients = [0.3, -0.02, 4e-4, -3e-6][: degree + 1]
    y = sum(c * x**k for k, c in enumerate(coefficients))
    fit = meta.poly_fit(x, y, degree)
    np.testing.assert_allclose(fit.coefficients, coefficients, rtol=1e-7, atol=1e-12)
    assert fit.r2 == pytest.approx(1.0)
    np.testing.assert_allclose(fit(x), y, rtol=1e-9, atol=1e-12)


def test_a_straight_line_through_three_points_by_hand():
    x, y = np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 3.0])
    fit = meta.poly_fit(x, y, 1)
    # slope 1.5, intercept -1/6; residuals 1/6, -1/3, 1/6
    np.testing.assert_allclose(fit.coefficients, [-1 / 6, 1.5])
    s2 = (1 / 36 + 1 / 9 + 1 / 36) / (3 - 2)
    assert fit.errors[1] == pytest.approx(np.sqrt(s2 / 2.0))  # sum (x - mean)^2 = 2
    sst = np.sum((y - y.mean()) ** 2)
    assert fit.r2 == pytest.approx(1 - (1 / 6) / sst)


def test_as_many_parameters_as_points_leave_no_error():
    x, y = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 3.0, 2.0, 5.0])
    fit = meta.poly_fit(x, y, 3)
    assert fit.r2 == pytest.approx(1.0) and fit.dof == 0
    assert np.all(np.isnan(fit.errors))
    with pytest.raises(ValueError, match="points"):
        meta.poly_fit(x[:3], y[:3], 3)


def _curve_fit():
    optimize = pytest.importorskip("scipy.optimize")
    return optimize.curve_fit


def _noisy(seed=3, n=12):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(12.0, 28.0, n))
    sigma = rng.uniform(0.005, 0.02, n)
    y = 0.9 - 0.05 * x + 1.1e-3 * x**2 + rng.normal(0.0, sigma)
    return x, y, sigma


def test_the_quadratic_is_the_curve_of_the_scripts_overparametrized_form():
    curve_fit = _curve_fit()
    x, y, _ = _noisy()
    fit = meta.poly_fit(x, y, 2)
    (a, b, c, d), _ = curve_fit(lambda x, a, b, c, d: a * (b * x + c * x**2) + d, x, y, maxfev=20000)
    grid = np.linspace(x.min(), x.max(), 50)
    np.testing.assert_allclose(fit(grid), a * (b * grid + c * grid**2) + d, rtol=1e-6)
    np.testing.assert_allclose(fit.coefficients, [d, a * b, a * c], rtol=1e-5)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_unweighted_errors_are_those_of_curve_fit_and_weighted_those_with_absolute_sigma(degree):
    curve_fit = _curve_fit()
    x, y, sigma = _noisy()

    def model(x, *p):
        return sum(pk * x**k for k, pk in enumerate(p))

    def chi2(p, w):
        return np.sum((w * (y - model(x, *p))) ** 2)

    # curve_fit's iteration stops a little short of the minimum for the cubic (relative 2e-6 in the
    # coefficients, measured, even at the tightest tolerances); the linear solution is the minimum
    # itself (`np.polyfit` gives it to 1e-12), so its chi2 is never larger.
    p0 = np.ones(degree + 1)
    tight = {"ftol": 1e-15, "xtol": 1e-15, "gtol": 1e-15}
    for weights, kwargs in ((np.ones_like(x), {}), (1 / sigma, {"sigma": sigma, "absolute_sigma": True})):
        p, cov = curve_fit(model, x, y, p0=p0, **kwargs, **tight)
        fit = meta.poly_fit(x, y, degree, sigma=kwargs.get("sigma"))
        assert fit.weighted == ("sigma" in kwargs)
        np.testing.assert_allclose(fit.coefficients, p, rtol=1e-5)
        np.testing.assert_allclose(fit.coefficients, np.polyfit(x, y, degree, w=weights)[::-1], rtol=1e-9)
        assert chi2(fit.coefficients, weights) <= chi2(p, weights) * (1 + 1e-12)
        np.testing.assert_allclose(fit.covariance, cov, rtol=1e-5)


def test_the_weighted_r2_uses_the_weighted_mean():
    x, y, sigma = _noisy()
    fit = meta.poly_fit(x, y, 1, sigma=sigma)
    w = 1 / sigma**2
    mean = np.sum(w * y) / np.sum(w)
    expected = 1 - np.sum(w * (y - fit(x)) ** 2) / np.sum(w * (y - mean) ** 2)
    assert fit.r2 == pytest.approx(expected)
    assert fit.chi2 == pytest.approx(np.sum(w * (y - fit(x)) ** 2))


def test_non_finite_points_are_left_out_and_counted():
    x = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    y = np.array([1.0, 2.0, 5.0, np.inf, 4.0])
    fit = meta.poly_fit(x, y, 1)
    assert fit.n == 3 and fit.n_dropped == 2
    np.testing.assert_allclose(fit.coefficients, [0.0, 1.0], atol=1e-12)


def test_q_is_the_gain_of_r2_with_the_chosen_sign():
    x = np.linspace(0.0, 10.0, 11)
    y = 1.0 + 0.5 * x - 0.08 * x**2  # rises, bends down
    lin, quad = meta.poly_fit(x, y, 1), meta.poly_fit(x, y, 2)
    gain = quad.r2 / lin.r2 - 1
    assert gain > 0
    # p1 > 0 (the slope at x = 0, the script's sign(b) when a > 0), p2 < 0, and the straight line
    # falls (slope 0.5 - 0.08 * 10 = -0.3 over 0 ... 10)
    assert meta.q_value(lin, quad, sign="p1") == pytest.approx(gain)
    assert meta.q_value(lin, quad, sign="p2") == pytest.approx(-gain)
    assert meta.q_value(lin, quad, sign="trend") == pytest.approx(-gain)
    shifted = meta.poly_fit(x - 20.0, y, 2)  # the same curve on x shifted: p1 changes sign, p2 does not
    assert np.sign(shifted.coefficients[1]) != np.sign(quad.coefficients[1])
    assert np.sign(shifted.coefficients[2]) == np.sign(quad.coefficients[2])
    flat = meta.poly_fit(x, (x - 5.0) ** 2, 1)  # no linear trend: R2_lin = 0
    assert np.isnan(meta.q_value(flat, meta.poly_fit(x, (x - 5.0) ** 2, 2)))
    with pytest.raises(ValueError):
        meta.q_value(lin, quad, sign="b")


# -- session file ---------------------------------------------------------------------------------


def _session(tmp_path):
    data, ranges = _dataset(tmp_path)
    measurement = meta.Measurement.new(
        epos=meta.FileRef(path=str(tmp_path / "al.epos"), size=123, modified="2026-11-24T10:00:00+01:00"),
        rrng=meta.FileRef(path=str(tmp_path / "al.rrng"), sha256="ab" * 32),
        metadata={"label": "Al 30 pJ", "date": "2026-11-24", "laser_energy_pJ": 30.0, "efficiency": 0.8},
    )
    measurement.result = meta.extract(data, ranges, SETTINGS)
    pending = meta.Measurement.new(epos=meta.FileRef(path=str(tmp_path / "b.epos")), metadata={"label": "pending"})
    return meta.Session(settings=SETTINGS, min_counts=meta.MinCounts(field=50), measurements=[measurement, pending])


def test_a_session_round_trips_through_its_file(tmp_path):
    session = _session(tmp_path)
    path = tmp_path / "s.limecompare"
    meta.save_session(session, path)
    loaded = meta.load_session(path)
    assert loaded.settings == session.settings and loaded.min_counts == session.min_counts
    assert [m.id for m in loaded.measurements] == [m.id for m in session.measurements]
    first, again = session.measurements[0], loaded.measurements[0]
    assert again.epos == first.epos and again.rrng == first.rrng and again.metadata == first.metadata
    assert again.result.means == first.result.means and again.result.composition == first.result.composition
    assert again.result.settings == first.result.settings
    for name in meta.LocalMaps.ARRAYS:
        np.testing.assert_array_equal(getattr(again.result.maps, name), getattr(first.result.maps, name))
    assert loaded.measurements[1].result is None and loaded.measurements[1].status == meta.PENDING


def test_the_session_file_is_a_zip_of_json_and_npz_with_format_and_version(tmp_path):
    path = tmp_path / "s.limecompare"
    meta.save_session(_session(tmp_path), path)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        header = json.loads(archive.read("session.json"))
    assert header["format"] == meta.FORMAT and header["version"] == meta.VERSION
    assert sum(name.startswith("maps/") and name.endswith(".npz") for name in names) == 1
    # standard JSON: no NaN literal
    with zipfile.ZipFile(path) as archive:
        assert b"NaN" not in archive.read("session.json")


def test_a_newer_or_foreign_session_file_is_refused(tmp_path):
    path = tmp_path / "s.limecompare"
    meta.save_session(_session(tmp_path), path)
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    for change, message in (({"version": meta.VERSION + 1}, "newer"), ({"format": "other"}, "not a LIME")):
        header = json.loads(members["session.json"])
        header.update(change)
        bad = tmp_path / "bad.limecompare"
        with zipfile.ZipFile(bad, "w") as archive:
            for name, content in members.items():
                archive.writestr(name, json.dumps(header) if name == "session.json" else content)
        with pytest.raises(ValueError, match=message):
            meta.load_session(bad)


def test_the_table_has_a_row_per_measurement_with_values_and_errors(tmp_path):
    session = _session(tmp_path)
    columns = meta.measurement_table(session)
    assert columns["label"] == ["Al 30 pJ", "pending"]
    assert columns["laser_energy_pJ"] == [30.0, None]
    assert columns["pme"][0] == pytest.approx(0.2) and columns["pme"][1] is None
    assert "pme_err" in columns and "composition_Al" in columns and "composition_O_err" in columns
    path = tmp_path / "t.csv"
    meta.write_table_csv(columns, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",")[:2] == ["label", "date"] and len(lines) == 3
