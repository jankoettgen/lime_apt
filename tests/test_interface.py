"""Tests for lime_apt.analysis.interface."""

import numpy as np

from lime_apt.analysis.interface import (
    Plane,
    concentration_proxigram,
    concentration_volume,
    fit_plane,
    isosurface_points,
    smooth_volume,
)


def test_concentration_volume_matches_hand_computation():
    # Same x layout as the multiplicity_volume tests: a gap creates a
    # genuinely empty middle bin. y/z are constant (single bin), so the
    # grid is effectively 1D along x.
    #   bin0, x in [0.1,1.1): 3 species0 + 1 species1 -> concentration 0.75
    #   bin1, x in [1.1,2.1): empty -> NaN
    #   bin2, x in [2.1,3.1]: 0 species0 + 2 species1 -> concentration 0.0
    x = np.array([0.1, 0.2, 0.3, 0.4, 2.5, 2.6])
    y = np.full(6, 0.5)
    z = np.full(6, 0.5)
    species_index = np.array([0, 0, 0, 1, 1, 1])

    result = concentration_volume(x, y, z, species_index, target_species=0, bin_size=1.0)

    assert list(result.x_edges) == [0.1, 1.1, 2.1, 3.1]
    assert list(result.count_volume[:, 0, 0]) == [4, 0, 2]
    assert result.concentration[0, 0, 0] == 0.75
    assert np.isnan(result.concentration[1, 0, 0])
    assert result.concentration[2, 0, 0] == 0.0


def test_concentration_volume_target_species_list_and_roi():
    x = np.array([0.1, 0.2, 0.3, 0.4, 2.5, 2.6])
    y = np.full(6, 0.5)
    z = np.full(6, 0.5)
    species_index = np.array([0, 0, 0, 1, 1, 1])

    # both species as target -> concentration is 1.0 wherever occupied
    both = concentration_volume(x, y, z, species_index, target_species=[0, 1], bin_size=1.0)
    assert both.concentration[0, 0, 0] == 1.0
    assert both.concentration[2, 0, 0] == 1.0

    # roi restricts to bin0's neighbourhood only -> grid no longer reaches bin2
    restricted = concentration_volume(
        x, y, z, species_index, target_species=0, bin_size=1.0,
        roi=((0.0, 2.0), (0.0, 1.0), (0.0, 1.0)),
    )
    assert list(restricted.x_edges) == [0.1, 1.1]


def test_smooth_volume_preserves_nan_voxels_and_recovers_constant_field_around_them():
    # Normalized convolution must reproduce a spatially constant field's
    # true value at every originally-valid voxel, regardless of nearby NaN
    # gaps or the exact Gaussian kernel weights -- an analytically exact
    # expectation, not an approximation. The NaN voxels themselves must
    # stay NaN: smoothing may change values, but must never turn a voxel
    # that was never measured into one that looks measured (see
    # smooth_volume's docstring -- this used to dilate a conical APT tip's
    # valid region into its surrounding NaN box).
    field = np.full((5, 5, 5), 3.5)
    field[2, 2, 2] = np.nan
    field[0, 0, 0] = np.nan

    smoothed = smooth_volume(field, sigma=1.0, bin_size=1.0)

    assert np.isnan(smoothed[2, 2, 2])
    assert np.isnan(smoothed[0, 0, 0])
    valid = np.isfinite(field)
    assert np.allclose(smoothed[valid], 3.5)


def test_smooth_volume_does_not_dilate_a_partial_valid_region_into_its_nan_surroundings():
    # A valid region occupying only part of the grid -- the shape a real
    # APT tip's pme_volume/concentration actually has, since voxels outside
    # the probe are NaN (see concentration_volume/multiplicity_volume's
    # min_counts) -- must keep exactly its own footprint after smoothing,
    # not grow into the surrounding NaN region. Reproduces the bug this
    # guards against directly: before the original mask was reapplied, this
    # same 4x4x4 valid cube inside an otherwise-NaN 20x20x20 grid ended up
    # with all 8000 voxels finite after smoothing at sigma_voxels=2.0 (a
    # kernel reach of ~8 voxels, comparable to the grid itself) -- NaN
    # voxels far outside the valid region were silently filled in from
    # nothing.
    field = np.full((20, 20, 20), np.nan)
    field[8:12, 8:12, 8:12] = 1.0
    original_valid = np.isfinite(field)

    smoothed = smooth_volume(field, sigma=2.0, bin_size=1.0)

    assert np.array_equal(np.isfinite(smoothed), original_valid)
    assert np.allclose(smoothed[original_valid], 1.0)
    assert np.all(np.isnan(smoothed[~original_valid]))


def test_smooth_volume_naive_zero_fill_would_differ():
    # Sanity check that NaN-awareness is doing something: naively treating
    # NaN as 0 and filtering without normalization pulls a *valid* voxel
    # next to the gap away from the true constant, unlike our NaN-aware
    # version. Checked at a voxel adjacent to the NaN gap, not at the gap
    # itself -- the gap now stays NaN either way (see
    # test_smooth_volume_preserves_nan_voxels_and_recovers_constant_field_around_them),
    # so it can no longer serve as the point of comparison.
    from lime_apt.analysis.interface import gaussian_filter

    field = np.full((5, 5, 5), 3.5)
    field[2, 2, 2] = np.nan

    smoothed = smooth_volume(field, sigma=1.0, bin_size=1.0)
    naive = gaussian_filter(np.nan_to_num(field, nan=0.0), 1.0)

    neighbor = (2, 2, 1)
    assert smoothed[neighbor] != naive[neighbor]
    assert np.isclose(smoothed[neighbor], 3.5)
    assert naive[neighbor] < 3.5


def test_isosurface_points_on_a_linear_field():
    # value(i, j, k) = x-coordinate of voxel i (constant in y, z), so the
    # only crossings of level=2.0 are along x, at exactly x=2.0, one per
    # (y, z) pair -- analytically known in full.
    edges_x = np.arange(6, dtype=float)  # 5 voxels, centres 0.5..4.5
    edges_y = np.arange(4, dtype=float)  # 3 voxels, centres 0.5,1.5,2.5
    edges_z = np.arange(4, dtype=float)
    centers_x = (edges_x[:-1] + edges_x[1:]) / 2

    volume = np.broadcast_to(centers_x[:, None, None], (5, 3, 3)).copy()

    points, axis_counts = isosurface_points(volume, edges_x, edges_y, edges_z, level=2.0)

    assert points.shape == (9, 3)
    assert np.allclose(points[:, 0], 2.0)
    expected_yz = {(y, z) for y in (0.5, 1.5, 2.5) for z in (0.5, 1.5, 2.5)}
    actual_yz = {(round(p[1], 6), round(p[2], 6)) for p in points}
    assert actual_yz == expected_yz
    # All crossings are along x (the field only varies in x); the field is
    # exactly constant in y and z, so no y- or z-direction edge crosses.
    assert axis_counts.tolist() == [9, 0, 0]


def test_isosurface_points_axis_counts_split_evenly_for_a_field_symmetric_in_all_three_axes():
    # value(i, j, k) = x + y + z is invariant under permuting the three
    # axes, so by that symmetry alone the level-3.0 crossings must split
    # exactly evenly across axis_counts -- the diagnostic this test checks
    # (isotropic noise looks like an even three-way split, unlike a real
    # planar interface) is the extreme case of this same symmetry.
    edges = np.arange(4, dtype=float)  # 3 voxels/axis, centres 0.5, 1.5, 2.5
    centers = (edges[:-1] + edges[1:]) / 2
    x, y, z = np.meshgrid(centers, centers, centers, indexing="ij")
    volume = x + y + z

    points, axis_counts = isosurface_points(volume, edges, edges, edges, level=3.0)

    assert points.shape == (9, 3)
    assert axis_counts.tolist() == [3, 3, 3]


def test_isosurface_points_no_crossing_next_to_nan():
    # value goes 0.0 -> 1.0 -> NaN along x; level=0.5 crosses only the
    # first edge, the edge touching NaN produces nothing.
    edges = np.arange(4, dtype=float)
    volume = np.array([[[0.0]], [[1.0]], [[np.nan]]])

    points, axis_counts = isosurface_points(
        volume, edges, np.array([0.0, 1.0]), np.array([0.0, 1.0]), level=0.5
    )

    assert points.tolist() == [[1.0, 0.5, 0.5]]
    assert axis_counts.tolist() == [1, 0, 0]


def test_fit_plane_recovers_known_tilted_plane():
    normal_true = np.array([1.0, 2.0, 3.0])
    normal_true /= np.linalg.norm(normal_true)
    p0 = np.array([1.0, 1.0, 1.0])

    # any orthonormal basis of the plane through p0
    seed = np.array([1.0, 0.0, 0.0])
    u = seed - np.dot(seed, normal_true) * normal_true
    u /= np.linalg.norm(u)
    v = np.cross(normal_true, u)

    rng = np.random.default_rng(0)
    a = rng.uniform(-5, 5, 200)
    b = rng.uniform(-5, 5, 200)
    points = p0 + np.outer(a, u) + np.outer(b, v)

    plane = fit_plane(points)

    # normal correct up to sign
    assert np.isclose(abs(np.dot(plane.normal, normal_true)), 1.0)
    assert plane.rms_distance < 1e-9
    # centroid must itself lie on the true plane
    assert abs(np.dot(plane.centroid - p0, normal_true)) < 1e-9


def test_fit_plane_orient_towards_both_directions():
    # a near-flat point cloud around z=0
    rng = np.random.default_rng(1)
    x = rng.uniform(-5, 5, 100)
    y = rng.uniform(-5, 5, 100)
    z = rng.normal(0, 1e-6, 100)
    points = np.stack([x, y, z], axis=-1)

    up = fit_plane(points, orient_towards=np.array([0.0, 0.0, 10.0]))
    down = fit_plane(points, orient_towards=np.array([0.0, 0.0, -10.0]))

    assert up.normal[2] > 0
    assert down.normal[2] < 0


def test_concentration_proxigram_separates_single_sided_species():
    # Same layout as test_multiplicity_proxigram.py's own
    # test_proxigram_separates_single_sided_multiples: z=0 plane, normal
    # +z, three ions per 0.5 nm bin. All species-1 ions on the negative
    # side, all species-0 ions on the positive side, so the species-0
    # concentration must be exactly 0 on the negative side and 1 on the
    # positive.
    plane = Plane(
        centroid=np.zeros(3),
        normal=np.array([0.0, 0.0, 1.0]),
        rms_distance=0.0,
        singular_values=np.array([1.0, 1.0, 0.0]),
    )

    z_neg = np.repeat([-2.25, -1.75, -1.25, -0.75, -0.25], 3)
    z_pos = np.repeat([0.25, 0.75, 1.25, 1.75, 2.25], 3)
    z = np.concatenate([z_neg, z_pos])
    x = np.zeros_like(z)
    y = np.zeros_like(z)
    species_index = np.concatenate([np.ones(15, dtype=int), np.zeros(15, dtype=int)])

    edges = np.arange(-2.5, 3.0, 0.5)
    result = concentration_proxigram(
        x, y, z, species_index, target_species=0, plane=plane, bins=edges, event=np.arange(z.size)
    )

    assert list(result.edges) == list(edges)
    assert list(result.n_ions) == [3] * 10
    assert list(result.fraction[:5]) == [0.0] * 5
    assert list(result.fraction[5:]) == [1.0] * 5
    assert np.allclose(result.fraction_err, 0.0)


def test_concentration_proxigram_excludes_unranged_ions_from_both_counts():
    # One bin, 2 species-0 ions and 1 unranged ion (species_index -1): the
    # unranged ion must not count towards n_ions or the concentration,
    # matching concentration_volume's own convention.
    plane = Plane(
        centroid=np.zeros(3),
        normal=np.array([0.0, 0.0, 1.0]),
        rms_distance=0.0,
        singular_values=np.array([1.0, 1.0, 0.0]),
    )
    z = np.array([0.1, 0.2, 0.3])
    x = np.zeros_like(z)
    y = np.zeros_like(z)
    species_index = np.array([0, 0, -1])

    result = concentration_proxigram(
        x, y, z, species_index, target_species=0, plane=plane, bins=np.array([0.0, 1.0]),
        event=np.arange(z.size),
    )

    assert result.n_ions[0] == 2
    assert result.fraction[0] == 1.0


def test_concentration_proxigram_default_bin_width_is_half_nm():
    plane = Plane(
        centroid=np.zeros(3),
        normal=np.array([0.0, 0.0, 1.0]),
        rms_distance=0.0,
        singular_values=np.array([1.0, 1.0, 0.0]),
    )
    z = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    x = np.zeros_like(z)
    y = np.zeros_like(z)
    species_index = np.zeros_like(z, dtype=int)

    result = concentration_proxigram(
        x, y, z, species_index, target_species=0, plane=plane, event=np.arange(z.size)
    )

    widths = np.diff(result.edges)
    assert np.allclose(widths, 0.5)


# -- orientation of the plane's normal towards the higher field (issue #110) --------------------------


def _ramp_field(direction, n=(12, 10, 14), level=None, nan_mask=None):
    """A field that is linear along `direction` on a unit grid, its isosurface points and the plane
    through them (the sign of whose normal is the SVD's)."""
    from lime_apt.analysis.interface import fit_plane, isosurface_points

    edges = [np.arange(k + 1, dtype=float) for k in n]
    centres = [(e[:-1] + e[1:]) / 2 for e in edges]
    grid = np.meshgrid(*centres, indexing="ij")
    direction = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    field = sum(g * d for g, d in zip(grid, direction))
    if nan_mask is not None:
        field = np.where(nan_mask(*grid), np.nan, field)
    middle = float(np.nanmean(field)) if level is None else level
    points, _ = isosurface_points(field, *edges, middle)
    return field, edges, fit_plane(points), direction


def _negated(plane):
    return Plane(plane.centroid, -plane.normal, plane.rms_distance, plane.singular_values)


def test_orient_plane_points_towards_the_higher_field_whatever_sign_the_svd_gave():
    from lime_apt.analysis.interface import orient_plane_towards_higher_field

    for direction in ([0, 0, 1.0], [0, 0, -1.0], [1.0, 0.0, 0.0], [-1.0, 0.2, 0.1], [0.3, -0.5, 0.8]):
        field, edges, plane, direction = _ramp_field(direction)
        for given in (plane, _negated(plane)):  # either sign the fit can return
            oriented = orient_plane_towards_higher_field(given, field, *edges)
            assert np.dot(oriented.normal, direction) > 0.99, direction
        a = orient_plane_towards_higher_field(plane, field, *edges)
        b = orient_plane_towards_higher_field(_negated(plane), field, *edges)
        np.testing.assert_array_equal(a.normal, b.normal)  # the same result, bit for bit


def test_orient_plane_changes_only_the_sign_of_the_normal():
    from lime_apt.analysis.interface import orient_plane_towards_higher_field

    field, edges, plane, _ = _ramp_field([0.3, -0.5, 0.8])
    oriented = orient_plane_towards_higher_field(plane, field, *edges)
    assert np.array_equal(oriented.normal, plane.normal) or np.array_equal(oriented.normal, -plane.normal)
    np.testing.assert_array_equal(oriented.centroid, plane.centroid)
    assert oriented.rms_distance == plane.rms_distance
    np.testing.assert_array_equal(oriented.singular_values, plane.singular_values)


def test_orient_plane_ignores_invalid_voxels_and_uses_only_the_neighbourhood_of_the_plane():
    from lime_apt.analysis.interface import orient_plane_towards_higher_field

    # a ramp in z, but far above the plane (z > 11) the field is made high *below*, i.e. a second,
    # opposite feature that a mean over the whole grid would weigh as much as the interface
    field, edges, plane, _ = _ramp_field([0, 0, 1.0])
    z = (edges[2][:-1] + edges[2][1:]) / 2
    far = np.broadcast_to(z > 12, field.shape)
    distorted = np.where(far, -1000.0 - field, field)
    assert distorted.mean() < np.nanmean(field)
    for given in (plane, _negated(plane)):
        assert orient_plane_towards_higher_field(given, distorted, *edges, band=3.0).normal[2] > 0.99
    # NaN voxels count for neither side
    holed = np.where(far, np.nan, field)
    for given in (plane, _negated(plane)):
        assert orient_plane_towards_higher_field(given, holed, *edges).normal[2] > 0.99


def test_orient_plane_without_a_valid_voxel_on_a_side_falls_back_to_a_fixed_sign():
    from lime_apt.analysis.interface import orient_plane_towards_higher_field

    field, edges, plane, _ = _ramp_field([0, 0, 1.0])
    nothing = np.full(field.shape, np.nan)
    a = orient_plane_towards_higher_field(plane, nothing, *edges)
    b = orient_plane_towards_higher_field(_negated(plane), nothing, *edges)
    np.testing.assert_array_equal(a.normal, b.normal)  # independent of the SVD's sign
    assert a.normal[np.argmax(np.abs(a.normal))] > 0  # the component of largest size is positive
