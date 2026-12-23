"""Projections of the reconstruction: the top view and side views at an angle (issues #72, #76).

The touchstone: for the top view and the side views at 0 and 90 degrees the 2D counts are the 3D
counts summed along z, y and x, bit for bit (the grids are the same). At any other angle they
match a plain NumPy reference (rotate, then `np.histogram2d`), also with ions on pixel edges. The
pooled PME per pixel and the pooled profile match the reference with a species selection, the
unranged ions and the minimum occupancy; the field on the pixels of a projection matches the
reference of the field map with those pixels, and its pixels coincide with the PME map's.
"""

from __future__ import annotations

import numpy as np
import pytest

from lime_apt.analysis.charge_states import charge_state_pairs
from lime_apt.analysis.field import field_projection_map
from lime_apt.analysis.multiplicity import (
    multiplicity_counts,
    multiplicity_map_counts,
    multiplicity_map_from_counts,
    multiplicity_map_profile,
    projection_edges,
)
from lime_apt.core.histogram import count_histograms, count_volumes
from lime_apt.core.pairs import Cancelled
from lime_apt.core.projection import SIDE, TOP, Projection
from lime_apt.io.field_coefficients import csr_coefficients_for
from lime_apt.io.rrng import RrngData
from lime_apt.reference import field as field_reference
from lime_apt.reference import pme_volume as reference

BIN = 0.5
ANGLES = [0.0, 37.0, 90.0, 123.4, 179.0, 180.0]


def _ions(n=6000, seed=5):
    """Coordinates as `read_epos` gives them (big-endian float32), events of 1-3 ions in order,
    per-ion multiplicity, species -2..3 (-1 unranged, -2 ambiguous); a few ions exactly on pixel
    edges of the 0.5 nm grid (x, y and z on multiples of 0.5 from the smallest value) and on the
    largest value."""
    rng = np.random.default_rng(seed)
    sizes = rng.choice([1, 2, 3], size=n, p=[0.5, 0.3, 0.2])
    sizes = sizes[: np.searchsorted(np.cumsum(sizes), n, side="right")]
    event = np.repeat(np.arange(sizes.size), sizes)
    mult = np.repeat(sizes, sizes).astype(np.int64)
    m = event.size
    x, y, z = ((lo + rng.random(m) * span) for lo, span in ((-6.0, 5.0), (1.0, 4.0), (-20.0, 8.0)))
    for values, lo in ((x, -6.0), (y, 1.0), (z, -20.0)):
        values[:2] = lo, lo + 5.0  # the extremes, so the edges lie at lo + k * 0.5
        values[2:40] = lo + 0.5 * rng.integers(0, 9, 38)  # on edges
    x, y, z = (v.astype(">f4") for v in (x, y, z))
    species = rng.integers(-2, 4, size=m)
    return x, y, z, mult, event, species


def _equal(a, b):
    return np.array_equal(a, b, equal_nan=True)


def _projection(view, theta=0.0):
    return Projection(view, theta)


# --- the projection on its own --------------------------------------------------------------


def test_exact_angles_take_the_coordinates_as_they_are():
    x, y, z, *_ = _ions(200)
    for theta, expected in ((0.0, x), (90.0, y), (180.0, -x)):
        h, v = Projection(SIDE, theta).columns(x, y, z)(0, x.size)
        assert h.dtype == np.dtype(">f4") or h.dtype == np.float32
        assert np.array_equal(h, expected) and np.array_equal(v, z)
    h, v = Projection(TOP).columns(x, y, z)(0, x.size)
    assert np.array_equal(h, x) and np.array_equal(v, y)


def test_another_angle_rotates_in_float64_like_the_reference():
    x, y, z, *_ = _ions(200)
    for theta in (37.0, 123.4):
        h, v = Projection(SIDE, theta).columns(x, y, z)(0, x.size)
        expected, _ = reference.projected(x, y, z, "side", theta)
        assert h.dtype == np.float64 and np.array_equal(h, expected)
        assert np.array_equal(v, z)


def test_cos_90_is_not_zero_in_floating_point_which_is_why_90_is_taken_exactly():
    x, y, _z, *_ = _ions(200)
    t = np.deg2rad(90.0)
    computed = np.asarray(x, dtype=np.float64) * np.cos(t) + np.asarray(y, dtype=np.float64) * np.sin(t)
    assert np.cos(t) != 0.0 and not np.array_equal(computed, np.asarray(y, dtype=np.float64))


def test_the_key_and_the_angle_are_rounded_alike_and_theta_means_nothing_for_the_top_view():
    assert Projection(SIDE, 37.00000001).key == Projection(SIDE, 37.0).key == (SIDE, 37.0)
    assert Projection(TOP, 55.0) == Projection(TOP) and Projection(TOP).key == (TOP,)
    with pytest.raises(ValueError):
        Projection(SIDE, 180.5)
    with pytest.raises(ValueError):
        Projection("front")


def test_axis_names_and_labels():
    assert Projection(TOP).axis_labels() == ("x (nm)", "y (nm)")
    assert Projection(SIDE, 0.0).axis_labels() == ("x (nm)", "z (nm)")
    assert Projection(SIDE, 90.0).axis_labels() == ("y (nm)", "z (nm)")
    assert Projection(SIDE, 30.0).axis_labels() == ("u at θ = 30° (nm)", "z (nm)")
    assert Projection(SIDE, 30.0).describe() == "side, θ = 30°"


def test_count_histograms_in_three_dimensions_is_count_volumes():
    x, y, z, mult, *_ = _ions()
    counts = multiplicity_counts(x, y, z, mult, BIN)
    edges = [counts.x_edges, counts.y_edges, counts.z_edges]

    def selections(start, stop):
        return None, mult[start:stop] > 1

    for block_size, n_threads in ((None, 1), (97, 3), (1, 2)):
        volumes = count_volumes(x, y, z, edges, selections, block_size=block_size, n_threads=n_threads)
        generic = count_histograms(
            lambda a, b: (x[a:b], y[a:b], z[a:b]), x.size, edges, selections, block_size=block_size, n_threads=n_threads
        )
        assert all(_equal(a, b) for a, b in zip(volumes, generic, strict=True))


# --- the touchstone: top, 0 and 90 degrees against the 3D counts ------------------------------


@pytest.mark.parametrize(
    "projection, axis",
    [(Projection(TOP), 2), (Projection(SIDE, 0.0), 1), (Projection(SIDE, 90.0), 0)],
    ids=["top-z", "side0-y", "side90-x"],
)
@pytest.mark.parametrize("species", [None, (0,), (-1,), (0, 3)])
@pytest.mark.parametrize("n_threads, block_size", [(1, None), (3, 101)])
def test_the_map_is_the_3d_counts_summed_along_the_direction_of_view(projection, axis, species, n_threads, block_size):
    x, y, z, mult, _, species_index = _ions()
    selection = {} if species is None else {"species_index": species_index, "species": species}
    volume = multiplicity_counts(x, y, z, mult, BIN, n_threads=n_threads, block_size=block_size, **selection)
    the_map = multiplicity_map_counts(x, y, z, mult, BIN, projection, n_threads=n_threads, block_size=block_size, **selection)
    edges_3d = (volume.x_edges, volume.y_edges, volume.z_edges)
    kept = [edges_3d[a] for a in range(3) if a != axis]
    if projection.view == SIDE and projection.theta == 90.0:
        kept = [volume.y_edges, volume.z_edges]
    assert _equal(the_map.h_edges, kept[0]) and _equal(the_map.v_edges, kept[1])
    assert _equal(the_map.count_map, volume.count_volume.sum(axis=axis))
    assert _equal(the_map.multi_map, volume.multi_volume.sum(axis=axis))


# --- any angle against the plain NumPy reference ------------------------------------------------


@pytest.mark.parametrize("theta", ANGLES)
@pytest.mark.parametrize("species", [None, (2,), (-1,)])
@pytest.mark.parametrize("min_counts", [1, 4])
def test_a_side_view_matches_rotation_and_histogram2d(theta, species, min_counts):
    x, y, z, mult, _, species_index = _ions()
    selected = None if species is None else np.isin(species_index, species)
    expected = reference.multiplicity_map(x, y, z, mult, BIN, "side", theta, min_counts, selected)
    selection = {} if species is None else {"species_index": species_index, "species": species}
    counts = multiplicity_map_counts(x, y, z, mult, BIN, Projection(SIDE, theta), block_size=211, n_threads=2, **selection)
    assert _equal(counts.h_edges, expected["h_edges"]) and _equal(counts.v_edges, expected["v_edges"])
    assert _equal(counts.count_map, expected["count_map"]) and _equal(counts.multi_map, expected["multi_map"])
    the_map = multiplicity_map_from_counts(counts, min_counts)
    assert _equal(the_map.pme_map, expected["pme_map"]) and the_map.min_counts == min_counts
    for axis in (0, 1):
        profile = multiplicity_map_profile(counts, axis, min_counts)
        assert _equal(profile.profile, reference.map_profile(expected, axis, min_counts))
        assert _equal(profile.edges, (expected["h_edges"], expected["v_edges"])[axis])


def test_the_top_view_matches_the_reference_and_holds_every_ion():
    x, y, z, mult, *_ = _ions()
    expected = reference.multiplicity_map(x, y, z, mult, BIN, "top")
    counts = multiplicity_map_counts(x, y, z, mult, BIN, Projection(TOP))
    assert _equal(counts.count_map, expected["count_map"]) and counts.count_map.sum() == x.size


def test_ions_on_pixel_edges_and_on_the_last_edge_go_where_histogramdd_puts_them():
    # x on every edge of a 1 nm grid from 0 to 3 (3 is the last edge: the last pixel), y and z alike
    x = np.array([0.0, 1.0, 2.0, 3.0, 0.5], dtype=">f4")
    y = np.zeros(5, dtype=">f4")
    z = np.array([0.0, 0.0, 1.0, 2.0, 2.0], dtype=">f4")
    mult = np.array([1, 2, 2, 1, 1])
    counts = multiplicity_map_counts(x, y, z, mult, 1.0, Projection(SIDE, 0.0))
    assert _equal(counts.h_edges, [0.0, 1.0, 2.0, 3.0]) and _equal(counts.v_edges, [0.0, 1.0, 2.0])
    expected = np.zeros((3, 2))
    for h, v in ((0, 0), (1, 0), (2, 1), (2, 1), (0, 1)):
        expected[h, v] += 1
    assert _equal(counts.count_map, expected)


def test_a_minimum_occupancy_reached_exactly_counts_and_one_below_does_not():
    x = np.array([0.1, 0.2, 0.3, 1.5], dtype=">f4")
    y = np.zeros(4, dtype=">f4")
    z = np.array([0.1, 5.0, 9.0, 0.1], dtype=">f4")  # the first three in one pixel of the top view
    mult = np.array([2, 1, 1, 1])
    counts = multiplicity_map_counts(x, y, z, mult, 1.0, Projection(TOP))
    assert counts.count_map[0, 0] == 3 and counts.multi_map[0, 0] == 1
    assert multiplicity_map_from_counts(counts, 3).pme_map[0, 0] == pytest.approx(1 / 3)
    assert np.isnan(multiplicity_map_from_counts(counts, 4).pme_map[0, 0])


def test_the_profile_pools_the_slice_and_applies_the_minimum_to_its_sum():
    """Two pixels of one slice, 1 ion (multiple) and 10 ions (single): pooled 1/11, not the mean
    of the pixel PMEs (0.5); at minimum occupancy 2 the slice counts though one pixel does not."""
    x = np.array([0.5] + [1.5] * 9 + [2.0], dtype=">f4")  # pixels [0.5, 1.5) and [1.5, 2.5]
    y = np.zeros(11, dtype=">f4")
    z = np.zeros(11, dtype=">f4")
    mult = np.array([2] + [1] * 10)
    counts = multiplicity_map_counts(x, y, z, mult, 1.0, Projection(SIDE, 0.0))
    assert counts.count_map.shape == (2, 1)
    profile = multiplicity_map_profile(counts, 1, min_counts=2)  # along z: one slice holding both pixels
    assert profile.profile[0] == pytest.approx(1 / 11)
    assert np.isnan(multiplicity_map_from_counts(counts, 2).pme_map[0, 0])


def test_a_map_of_twice_the_pixel_size_shares_every_edge_of_the_finer_one():
    x, y, z, *_ = _ions()
    for projection in (Projection(TOP), Projection(SIDE, 0.0), Projection(SIDE, 37.0)):
        fine = projection_edges(x, y, z, 1.0, projection)
        coarse = projection_edges(x, y, z, 2.0, projection)
        for f, c in zip(fine, coarse, strict=True):
            inside = c[c <= f[-1]]
            assert np.isin(inside, f).all(), projection
            assert c[-1] - f[-1] < 2.0  # the coarse grid ends at most one coarse pixel beyond


def test_cancel_stops_the_counting():
    import threading

    x, y, z, mult, *_ = _ions()
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        multiplicity_map_counts(x, y, z, mult, BIN, Projection(SIDE, 37.0), block_size=100, n_threads=1, cancel=cancel)


# --- the field on a projection -----------------------------------------------------------------

AL_LOW, AL_HIGH, ELSEWHERE = 27.0, 13.5, 40.0


def _al_ranges():
    return RrngData(
        species_names=["Al"],
        species_colors=[None],
        species_composition=[(("Al", 1),)],
        n_atoms=np.array([1], dtype=np.int64),
        range_lower=np.array([13.4, 26.9]),
        range_upper=np.array([13.6, 27.1]),
        range_species=np.array([0, 0], dtype=np.int64),
        overlaps=[],
    )


def _field_ions(seed=3):
    """Ions of Al2+, Al+ and elsewhere at random positions; the ratio of the two charge states
    rises with x, so the pixels differ."""
    x, y, z, mult, event, _ = _ions(20000, seed)
    rng = np.random.default_rng(seed)
    p_high = 0.15 + 0.1 * (np.asarray(x, dtype=float) + 6.0) / 5.0
    draw = rng.random(x.size)
    m_n = np.where(draw < p_high, AL_HIGH, np.where(draw < 0.8, AL_LOW, ELSEWHERE)).astype(np.float32)
    return m_n, event, x, y, z, mult


@pytest.mark.parametrize("view, theta", [("top", 0.0), ("side", 0.0), ("side", 90.0), ("side", 37.0), ("side", 123.4)])
def test_the_field_on_a_projection_matches_the_reference(view, theta):
    m_n, event, x, y, z, _ = _field_ions()
    ranges = _al_ranges()
    (pair,) = charge_state_pairs(ranges)
    coefficients = csr_coefficients_for(pair.element, pair.n_low)
    a, b = coefficients.a, coefficients.b
    result = field_projection_map(m_n, event, x, y, z, ranges, pair, Projection(view, theta), 1.0, 50)
    expected = field_reference.projection_field_map(
        m_n, event, x, y, z, ranges.range_lower, ranges.range_upper, pair.high_ranges, pair.low_ranges, a, b,
        1.0, view, theta, min_counts=50,
    )  # fmt: skip
    assert _equal(result.h_edges, expected["h_edges"]) and _equal(result.v_edges, expected["v_edges"])
    r = result.result
    assert _equal(result.grid(r.high), expected["high"]) and _equal(result.grid(r.low), expected["low"])
    assert _equal(result.grid(r.valid), expected["valid"])
    assert r.valid.sum() > 5
    np.testing.assert_allclose(result.grid(r.csr), expected["csr"], rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(result.grid(r.csr_err), expected["csr_err"], rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(result.grid(r.field), expected["field"], rtol=1e-12, equal_nan=True)


def test_the_top_field_counts_are_the_3d_counts_of_both_peaks_summed_along_z():
    m_n, event, x, y, z, mult = _field_ions()
    ranges = _al_ranges()
    (pair,) = charge_state_pairs(ranges)
    result = field_projection_map(m_n, event, x, y, z, ranges, pair, Projection(TOP), 1.0)
    volume = multiplicity_counts(x, y, z, mult, 1.0)
    edges = [volume.x_edges, volume.y_edges, volume.z_edges]
    position = np.column_stack([x, y, z])
    for peak, counted in ((AL_HIGH, result.result.high), (AL_LOW, result.result.low)):
        expected = np.histogramdd(position[m_n == np.float32(peak)], bins=edges)[0].sum(axis=2)
        assert _equal(result.grid(counted), expected)


def test_the_field_pixels_are_those_of_the_pme_map_and_the_selection_does_not_move_them():
    m_n, event, x, y, z, mult = _field_ions()
    ranges = _al_ranges()
    (pair,) = charge_state_pairs(ranges)
    projection = Projection(SIDE, 37.0)
    pme = multiplicity_map_counts(x, y, z, mult, 2.0, projection)
    singles = np.asarray(mult) == 1

    def keep(start, stop):
        return singles[start:stop]

    every = field_projection_map(m_n, event, x, y, z, ranges, pair, projection, 2.0)
    kept = field_projection_map(m_n, event, x, y, z, ranges, pair, projection, 2.0, keep=keep)
    for result in (every, kept):
        assert _equal(result.h_edges, pme.h_edges) and _equal(result.v_edges, pme.v_edges)
    coefficients = csr_coefficients_for(pair.element, pair.n_low)
    a, b = coefficients.a, coefficients.b
    expected = field_reference.projection_field_map(
        m_n, event, x, y, z, ranges.range_lower, ranges.range_upper, pair.high_ranges, pair.low_ranges, a, b,
        2.0, "side", 37.0, kept=singles,
    )  # fmt: skip
    assert _equal(kept.grid(kept.result.high), expected["high"]) and _equal(kept.grid(kept.result.low), expected["low"])
    assert kept.result.high.sum() < every.result.high.sum()
