"""The cylinder ROI of the interface analysis (issue #127, `lime_apt.analysis.cylinder`): which ions are
inside, the angles of the axis, the profile along the axis -- the proxigram's computation with
another selection and position -- and where the axis crosses the isosurface.

The two-layer specimen with an oblique flat boundary is synthetic (`synthetic_isosurface._events`):
PME 0.8 above the boundary, 0.4 below, the same ion density on both sides. The limits on the step and
the marker come from a measurement over five seeds (measurement script outside the repository): the step of
a cylinder normal to the boundary 0.9 to 1.3 nm wide (ramp fit), of one along z 3.9 to 6.1 nm; the
step of the normal cylinder -0.05 to +0.10 nm from where the boundary is, of the one along z -0.31 to
+0.19 nm; the marker -0.13 to +0.46 nm (1 nm voxels). The tests allow about twice that.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import synthetic_isosurface as synth

from lime_apt.analysis.cylinder import (
    BOUNDARY_TOLERANCE,
    Cylinder,
    angles_from_axis,
    axis_crossings,
    axis_from_angles,
    concentration_cylinder_profile,
    multiplicity_cylinder_profile,
)
from lime_apt.analysis.interface import Plane, concentration_proxigram
from lime_apt.analysis.isosurface import isosurface_field
from lime_apt.analysis.multiplicity import multiplicity_counts, multiplicity_proxigram

# -- which points are inside ----------------------------------------------------------------------


def test_inside_along_z_by_hand_with_points_exactly_on_the_mantle_and_the_caps():
    """Center (1, 2, 3), radius 2, length 6: the caps at z = 0 and z = 6. The boundary belongs to the
    cylinder (closed); a micrometre-of-a-nanometre beyond it does not."""
    cylinder = Cylinder.from_angles((1.0, 2.0, 3.0), 2.0, 6.0, 0.0, 0.0)
    assert cylinder.axis == (0.0, 0.0, 1.0)
    points = {
        (1.0, 2.0, 3.0): True,  # the center
        (2.5, 2.0, 3.0): True,  # 1.5 from the axis
        (1.0, 4.5, 3.0): False,  # 2.5 from the axis
        (3.0, 2.0, 3.0): True,  # on the mantle
        (1.0, 0.0, 5.0): True,  # on the mantle
        (1.0 + math.sqrt(2.0), 2.0 + math.sqrt(2.0), 1.0): True,  # on the mantle, diagonal
        (1.0, 2.0, 6.0): True,  # on the upper cap
        (1.0, 2.0, 0.0): True,  # on the lower cap
        (2.0, 3.0, 0.0): True,  # on the lower cap, off the axis
        (3.0, 2.0, 6.0): True,  # on the rim
        (3.0 + 1e-6, 2.0, 3.0): False,  # just beyond the mantle
        (1.0, 2.0, 6.0 + 1e-6): False,  # just beyond the upper cap
        (1.0, 2.0, -1e-6): False,  # just beyond the lower cap
        (1.0, 2.0, 7.0): False,
    }
    x, y, z = np.array(list(points)).T
    assert cylinder.contains(x, y, z).tolist() == list(points.values())


def _basis(axis):
    """Two unit vectors normal to `axis` and to each other (by hand, not through the module)."""
    a = np.asarray(axis)
    u = np.cross(a, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def test_inside_an_oblique_cylinder_by_hand_with_points_on_the_mantle_and_the_caps():
    """theta 35 deg, phi -60 deg: points given by their position t along the axis and r from it, built
    from the axis and two vectors normal to it. On the boundary (|t| = 5 or r = 3) they are inside
    however the rounding of double precision falls (the tolerance, `BOUNDARY_TOLERANCE`); 1e-6 nm
    beyond it they are outside."""
    center = (12.3, -4.7, 30.1)
    cylinder = Cylinder.from_angles(center, 3.0, 10.0, 35.0, -60.0)
    a = np.array([math.sin(math.radians(35)) * math.cos(math.radians(-60)),
                  math.sin(math.radians(35)) * math.sin(math.radians(-60)), math.cos(math.radians(35))])  # fmt: skip
    np.testing.assert_allclose(cylinder.axis, a, rtol=0, atol=1e-15)
    u, v = _basis(a)
    rng = np.random.default_rng(7)
    cases = [(0.0, 0.0, True), (5.0, 0.0, True), (-5.0, 0.0, True), (5.0, 1.5, True), (-5.0, 3.0, True),
             (2.0, 3.0, True), (0.0, 2.999999, True), (5.0 + 1e-6, 0.0, False), (-5.0 - 1e-6, 1.0, False),
             (2.0, 3.0 + 1e-6, False), (6.0, 0.0, False), (0.0, 4.0, False)]  # fmt: skip
    # many points exactly on the mantle and on the caps, around the axis
    for alpha in rng.uniform(0, 2 * np.pi, 200):
        cases.append((float(rng.uniform(-5, 5)), 3.0, True, alpha))
        cases.append((5.0 if alpha < np.pi else -5.0, float(rng.uniform(0, 3)), True, alpha))
    points, expected = [], []
    for case in cases:
        t, r, inside = case[:3]
        alpha = case[3] if len(case) > 3 else 0.7
        points.append(np.asarray(center) + t * a + r * (math.cos(alpha) * u + math.sin(alpha) * v))
        expected.append(inside)
    x, y, z = np.array(points).T
    assert cylinder.contains(x, y, z).tolist() == expected


def test_the_tolerance_lies_far_below_the_resolution_of_float32_coordinates():
    assert BOUNDARY_TOLERANCE <= 1e-9
    assert np.spacing(np.float32(100.0)) > 1000 * BOUNDARY_TOLERANCE


def test_the_position_is_measured_from_the_center_along_the_axis_and_clipped_to_the_caps():
    cylinder = Cylinder.from_angles((1.0, 1.0, 1.0), 1.0, 8.0, 90.0, 90.0)  # along +y
    np.testing.assert_allclose(cylinder.axis, (0.0, 1.0, 0.0), atol=1e-16)
    x, y, z = np.array([[1.0, 1.0, 1.0], [1.0, 3.5, 1.0], [1.0, -2.0, 1.0], [5.0, 9.0, 1.0]]).T
    np.testing.assert_allclose(cylinder.axial_distance(x, y, z), [0.0, 2.5, -3.0, 8.0], atol=1e-12)
    np.testing.assert_allclose(cylinder.position(x, y, z), [0.0, 2.5, -3.0, 4.0], atol=1e-12)


def test_profile_edges_run_from_minus_to_plus_half_the_length():
    cylinder = Cylinder((0, 0, 0), (0, 0, 1), 1.0, 10.0)
    edges = cylinder.profile_edges(0.5)
    assert edges.size == 21 and edges[0] == -5.0 and edges[-1] == 5.0
    np.testing.assert_allclose(np.diff(edges), 0.5)
    odd = Cylinder((0, 0, 0), (0, 0, 1), 1.0, 10.2).profile_edges(0.5)
    assert odd.size == 22 and odd[0] == -5.1 and odd[-1] == 5.1
    assert odd[-1] - odd[-2] == pytest.approx(0.2)  # the last bin is narrower
    assert Cylinder((0, 0, 0), (0, 0, 1), 1.0, 0.3).profile_edges(0.5).tolist() == [-0.15, 0.15]


@pytest.mark.parametrize(
    "kwargs",
    [{"radius": 0.0}, {"radius": -1.0}, {"length": 0.0}, {"length": float("nan")}, {"axis": (0, 0, 0)}],
)
def test_a_cylinder_needs_a_positive_radius_and_length_and_a_direction(kwargs):
    arguments = {"center": (0, 0, 0), "axis": (0, 0, 1), "radius": 1.0, "length": 2.0} | kwargs
    with pytest.raises(ValueError):
        Cylinder(**arguments)


# -- angles ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("theta", [0.0, 0.5, 10.0, 35.0, 90.0, 135.0, 179.5, 180.0])
@pytest.mark.parametrize("phi", [-170.0, -60.0, 0.0, 45.0, 180.0])
def test_angles_and_unit_vector_there_and_back_also_at_the_poles(theta, phi):
    axis = axis_from_angles(theta, phi)
    assert np.linalg.norm(axis) == pytest.approx(1.0, abs=1e-15)
    expected = [math.sin(math.radians(theta)) * math.cos(math.radians(phi)),
                math.sin(math.radians(theta)) * math.sin(math.radians(phi)), math.cos(math.radians(theta))]  # fmt: skip
    np.testing.assert_allclose(axis, expected, rtol=0, atol=1e-15)
    back_theta, back_phi = angles_from_axis(axis, phi_hint=phi)
    assert back_theta == pytest.approx(theta, abs=1e-12)
    assert back_phi == pytest.approx(phi, abs=1e-9)  # at a pole: the hint
    np.testing.assert_allclose(axis_from_angles(back_theta, back_phi), axis, rtol=0, atol=1e-15)


def test_the_poles_are_exact_and_keep_the_azimuth_given():
    assert axis_from_angles(0.0, 73.0).tolist() == [0.0, 0.0, 1.0]
    assert axis_from_angles(180.0, -20.0).tolist() == [0.0, 0.0, -1.0]
    assert angles_from_axis((0.0, 0.0, 5.0), phi_hint=33.0) == (0.0, 33.0)
    assert angles_from_axis((0.0, 0.0, -2.0), phi_hint=-120.0) == (180.0, -120.0)
    assert angles_from_axis((-1.0, 0.0, 0.0)) == (90.0, 180.0)  # (-180, 180]
    with pytest.raises(ValueError):
        angles_from_axis((0.0, 0.0, 0.0))


# -- one code path with the proxigram -------------------------------------------------------------


def _sphere():
    return synth.sphere(seed=3, density=3.0)


def test_with_every_ion_inside_the_profile_is_the_proxigram_across_the_axis_plane_bit_for_bit():
    """A cylinder holding every ion, on the edges of a proxigram: the plane through its center normal to
    its axis gives the same numbers, bit for bit -- the same computation (`multiplicity_proxigram`)."""
    data = _sphere()
    normal = axis_from_angles(40.0, 110.0)
    center = (24.0, 24.0, 24.0)
    cylinder = Cylinder(center, tuple(normal), 200.0, 100.0)
    assert cylinder.contains(data.x, data.y, data.z).all()
    profile = multiplicity_cylinder_profile(data.x, data.y, data.z, data.mult, cylinder, 0.5, event=data.event)
    plane = Plane(np.asarray(center), normal, 0.0, np.zeros(3))
    edges = -50.0 + np.arange(201) * 0.5  # the view's proxigram edges for a maximum distance of 50 nm
    np.testing.assert_array_equal(profile.edges, edges)
    proxigram = multiplicity_proxigram(data.x, data.y, data.z, data.mult, plane, bins=edges, event=data.event)
    for name in ("edges", "fraction", "n_ions", "fraction_err"):
        np.testing.assert_array_equal(getattr(profile, name), getattr(proxigram, name), err_msg=name)


def test_a_cylinder_is_the_proxigram_of_its_ions_and_bins_for_both_quantities():
    """The same events and bins into the proxigram -- the plane along the axis, the cylinder as the ion
    mask -- give the cylinder's profile and errors bit for bit, for the local PME and a concentration."""
    data = _sphere()
    species = synth.with_species(data, seed=4)
    cylinder = Cylinder.from_angles((24.3, 23.7, 24.9), 6.0, 30.0, 63.0, -25.0)
    edges = cylinder.profile_edges(0.5)
    inside = cylinder.contains(data.x, data.y, data.z)
    assert 1000 < inside.sum() < data.x.size // 4
    pme = multiplicity_cylinder_profile(data.x, data.y, data.z, data.mult, cylinder, 0.5, event=data.event)
    reference = multiplicity_proxigram(
        data.x, data.y, data.z, data.mult, cylinder.axis_plane(), bins=edges, event=data.event, ion_mask=cylinder.contains
    )
    concentration = concentration_cylinder_profile(data.x, data.y, data.z, species, 0, cylinder, 0.5, event=data.event)
    reference_c = concentration_proxigram(
        data.x, data.y, data.z, species, 0, cylinder.axis_plane(), bins=edges, event=data.event, ion_mask=cylinder.contains
    )
    for got, expected in ((pme, reference), (concentration, reference_c)):
        for name in ("edges", "fraction", "n_ions", "fraction_err"):
            np.testing.assert_array_equal(getattr(got, name), getattr(expected, name), err_msg=name)
    assert pme.n_ions.sum() == inside.sum()
    assert concentration.n_ions.sum() == (inside & (species >= 0)).sum()
    finite = np.isfinite(pme.fraction_err)
    assert finite.sum() > 40 and (pme.fraction_err[finite] > 0).all()


def test_an_ion_just_beyond_a_cap_is_counted_at_the_cap():
    cylinder = Cylinder((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0, 4.0)
    x = np.zeros(4)
    y = np.zeros(4)
    z = np.array([2.0 + BOUNDARY_TOLERANCE / 2, -2.0, 0.1, 2.5])
    mult = np.array([2, 2, 1, 1])
    event = np.array([0, 0, 1, 2])
    profile = multiplicity_cylinder_profile(x, y, z, mult, cylinder, 1.0, event=event)
    assert profile.n_ions.tolist() == [1, 0, 1, 1]


# -- the oblique boundary -------------------------------------------------------------------------

BOX = 32.0
NORMAL = axis_from_angles(35.0, 20.0)  # of the boundary, towards the higher PME
BOUNDARY = np.full(3, BOX / 2)  # a point on it
D = 3.0  # the cylinders' center lies this far below it


def _two_layers(seed):
    ions, mult, event, _ = synth._events(
        (BOX,) * 3, lambda p: (p - BOUNDARY) @ NORMAL > 0, 0.8, 0.4, 10.0, seed, 0.3
    )
    return ions.T, mult, event


def _ramp_width(profile, low=0.4, high=0.8):
    """`(position, width)` of the linear ramp from `low` to `high` that fits the profile best."""
    centers = (profile.edges[:-1] + profile.edges[1:]) / 2
    t0 = np.arange(-12.0, 12.001, 0.05)[:, None, None]
    w = np.arange(0.1, 12.001, 0.1)[None, :, None]
    model = low + (high - low) * np.clip((centers[None, None, :] - t0) / w + 0.5, 0, 1)
    error = np.nansum((profile.fraction[None, None, :] - model) ** 2, axis=2)
    i, j = np.unravel_index(np.argmin(error), error.shape)
    return float(t0[i, 0, 0]), float(w[0, j, 0])


@pytest.fixture(scope="module")
def two_layers():
    return _two_layers(seed=1)


def test_a_cylinder_normal_to_an_oblique_boundary_shows_a_sharp_step_at_its_distance(two_layers):
    (x, y, z), mult, event = two_layers
    center = BOUNDARY - D * NORMAL
    normal_cylinder = Cylinder(tuple(center), tuple(NORMAL), 4.0, 24.0)
    step, width = _ramp_width(multiplicity_cylinder_profile(x, y, z, mult, normal_cylinder, 0.5, event=event))
    assert abs(step - D) <= 0.3 and width < 2.0, (step, width)
    # along z through the same center the boundary is crossed at D / cos(theta), smeared over the
    # cylinder's cross-section: 2 r tan(35 deg) = 5.6 nm
    along_z = Cylinder(tuple(center), (0.0, 0.0, 1.0), 4.0, 24.0)
    step_z, width_z = _ramp_width(multiplicity_cylinder_profile(x, y, z, mult, along_z, 0.5, event=event))
    assert abs(step_z - D / NORMAL[2]) <= 0.6 and width_z > 3.0, (step_z, width_z)


def _field(x, y, z, mult):
    counts = multiplicity_counts(x, y, z, mult, 1.0)
    field, _ = isosurface_field(counts.multi_volume, counts.count_volume, 5, 1.0, 1.5, 0.0)
    return field, (counts.x_edges, counts.y_edges, counts.z_edges)


def test_the_marker_lies_at_the_distance_and_step_and_marker_move_with_the_cylinder(two_layers):
    """With the isosurface at 0.6 (between the plateaus) the axis crosses it once, at D; the cylinder
    shifted by s along its axis shows the step and the marker at D - s, its center still at 0."""
    (x, y, z), mult, event = two_layers
    field, edges = _field(x, y, z, mult)
    for shift in (0.0, 2.5, -4.0):
        center = BOUNDARY - D * NORMAL + shift * NORMAL
        cylinder = Cylinder(tuple(center), tuple(NORMAL), 4.0, 24.0)
        markers = axis_crossings(field, edges, 0.6, cylinder)
        assert markers.size == 1 and abs(markers[0] - (D - shift)) <= 1.0, (shift, markers)
        profile = multiplicity_cylinder_profile(x, y, z, mult, cylinder, 0.5, event=event)
        assert profile.edges[0] == -12.0 and profile.edges[-1] == 12.0
        step, width = _ramp_width(profile)
        assert abs(step - (D - shift)) <= 0.3 and width < 2.0, (shift, step, width)


def test_no_marker_without_a_crossing_within_the_length_or_without_a_field(two_layers):
    (x, y, z), mult, _ = two_layers
    field, edges = _field(x, y, z, mult)
    short = Cylinder(tuple(BOUNDARY - 8.0 * NORMAL), tuple(NORMAL), 4.0, 6.0)  # ends 5 nm before the boundary
    assert axis_crossings(field, edges, 0.6, short).size == 0
    assert axis_crossings(np.full(field.shape, np.nan), edges, 0.6, short).size == 0
    outside = Cylinder((500.0, 500.0, 500.0), (0.0, 0.0, 1.0), 4.0, 6.0)  # not on the grid at all
    assert axis_crossings(field, edges, 0.6, outside).size == 0
    assert axis_crossings(field[:1], (edges[0][:2], edges[1], edges[2]), 0.6, short).size == 0  # one voxel thick


# -- crossings on fields known exactly ------------------------------------------------------------


def _grid(n=24, voxel=1.0):
    edges = [np.arange(n + 1) * voxel for _ in range(3)]
    centers = [(e[:-1] + e[1:]) / 2 for e in edges]
    return edges, np.meshgrid(*centers, indexing="ij")


def test_a_linear_field_is_crossed_exactly_where_it_is_at_the_level():
    """Trilinear interpolation reproduces a linear field: the crossing is exact."""
    edges, (gx, gy, gz) = _grid()
    n = axis_from_angles(50.0, 30.0)
    field = 0.05 * ((gx - 12.0) * n[0] + (gy - 12.0) * n[1] + (gz - 12.0) * n[2]) + 0.5  # 0.5 on the plane
    cylinder = Cylinder.from_angles((12.0, 12.0, 12.0), 2.0, 16.0, 20.0, -40.0)
    (marker,) = axis_crossings(field, edges, 0.6, cylinder)
    # 0.6 where (p - 12) . n = 2 nm; along the axis p = c + t a: t = 2 / (a . n)
    assert marker == pytest.approx(2.0 / float(np.dot(cylinder.axis, n)), abs=1e-9)


def test_a_thin_layer_gives_two_markers():
    """A layer 6 nm thick (a tent of the field, highest in its middle plane): two crossings at the level
    halfway up, 3 nm either side of the middle along the normal."""
    edges, (gx, gy, gz) = _grid(32)
    n = axis_from_angles(25.0, 70.0)
    distance = (gx - 16.0) * n[0] + (gy - 16.0) * n[1] + (gz - 16.0) * n[2]
    field = np.clip(1.0 - np.abs(distance) / 6.0, 0.0, None)
    cylinder = Cylinder((16.0, 16.0, 16.0), tuple(n), 2.0, 20.0)
    markers = axis_crossings(field, edges, 0.5, cylinder)
    np.testing.assert_allclose(markers, [-3.0, 3.0], atol=1e-9)
    # with a voxel that does not count next to a crossing, it is still found (left out of the average)
    holed = field.copy()
    holed[tuple(np.floor(np.array([16.0, 16.0, 16.0]) + 3.0 * n).astype(int))] = np.nan
    assert axis_crossings(holed, edges, 0.5, cylinder).size == 2


def test_with_features_only_a_crossing_of_a_drawn_feature_counts():
    """`labels` (isosurface mode): the crossings of a region below the minimum feature size (label 0)
    are not markers."""
    edges, (gx, gy, gz) = _grid(32)
    n = axis_from_angles(25.0, 70.0)
    distance = (gx - 16.0) * n[0] + (gy - 16.0) * n[1] + (gz - 16.0) * n[2]
    field = np.clip(1.0 - np.abs(distance) / 6.0, 0.0, None)
    cylinder = Cylinder((16.0, 16.0, 16.0), tuple(n), 2.0, 20.0)
    labels = ((field >= 0.5) & (distance > 0)).astype(np.int32)  # only the upper half is a feature
    markers = axis_crossings(field, edges, 0.5, cylinder, labels=labels)
    np.testing.assert_allclose(markers, [3.0], atol=1e-9)
    assert axis_crossings(field, edges, 0.5, cylinder, labels=np.zeros_like(labels)).size == 0
