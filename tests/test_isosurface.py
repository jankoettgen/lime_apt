"""The isosurface mode of the interface view (issue #109): `lime_apt.analysis.isosurface` and the
marching cubes of `lime_apt.app._isosurface_mesh`, on cases with a known answer -- a sphere and a
cylinder of higher PME (or concentration) in a box (`synthetic_isosurface`), fields given
analytically, and small hand-built grids. Moved from the prototype's tests (step 1,
`tests/test_issue109_isosurface.py`), which keeps what only the prototype has.
"""

from __future__ import annotations

import numpy as np
import pytest
import synthetic_isosurface as synth

from lime_apt.analysis import isosurface as iso
from lime_apt.analysis.interface import concentration_counts
from lime_apt.analysis.multiplicity import multiplicity_counts

pytest.importorskip("pyqtgraph")
from lime_apt.app._isosurface_mesh import (
    isosurface_mesh,  # needs pyqtgraph: the gui extra
)


class _Result:
    """What the interface view's worker computes up to the features (`IsoFeatureWorker`)."""

    def __init__(self, counts, field, valid, level, side, labels, features):
        self.grid = iso.Grid((counts.x_edges, counts.y_edges, counts.z_edges))
        self.counts, self.field, self.valid = counts, field, valid
        self.level, self.side, self.labels, self.features = level, side, labels, features

    def signed_distance(self, selected):
        return iso.SignedDistance.build(self.field, self.valid, self.level, self.grid, self.labels, selected, self.side)


def _pipeline(x, y, z, mult, event, *, bin_size, min_counts, sigma, level, side="above", min_voxels=1, margin=0.0):
    counts = multiplicity_counts(x, y, z, mult, bin_size)
    field, valid = iso.isosurface_field(counts.multi_volume, counts.count_volume, min_counts, bin_size, sigma, margin)
    grid = iso.Grid((counts.x_edges, counts.y_edges, counts.z_edges))
    labels, features = iso.find_features(field, valid, level, grid, counts.count_volume, side, min_voxels,
                                         numerator_volume=counts.multi_volume)  # fmt: skip
    return _Result(counts, field, valid, level, side, labels, features)


def _pme_proxigram(result, selected, x, y, z, mult, event, edges, **kwargs):
    distance = result.signed_distance(selected)
    return iso.multiplicity_feature_proxigram(distance, x, y, z, mult, edges, event=event, **kwargs)


def _mesh_of(result):
    return isosurface_mesh(result.field, result.valid, result.level, result.grid, labels=result.labels)


# -- small grids --------------------------------------------------------------------------------


def _grid(shape, bin_size=1.0):
    return iso.Grid(tuple(np.arange(n + 1) * bin_size for n in shape))


def test_grid_maps_voxel_centres_to_index_coordinates():
    grid = iso.Grid((np.array([2.0, 4.0, 6.0]), np.array([0.0, 2.0]), np.array([-1.0, 1.0, 3.0, 5.0])))
    assert grid.shape == (2, 1, 3)
    assert grid.bin_size == 2.0
    index = grid.to_index(np.array([3.0, 5.0]), np.array([1.0, 1.0]), np.array([0.0, 4.0]))
    np.testing.assert_allclose(index, [[0.0, 1.0], [0.0, 0.0], [0.0, 2.0]])
    np.testing.assert_allclose(grid.to_world(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 2.0]])), [[3.0, 1.0, 0.0], [5.0, 1.0, 4.0]])


def test_features_join_diagonal_neighbours_and_drop_small_ones():
    field = np.zeros((6, 6, 6))
    field[1, 1, 1] = field[2, 2, 2] = 1.0  # touch at a corner only: one feature with 26-connectivity
    field[4, 4, 4] = 1.0  # a single voxel on its own
    valid = np.ones(field.shape, bool)
    counts = np.full(field.shape, 10)
    labels, features = iso.find_features(field, valid, 0.5, _grid(field.shape), counts, min_voxels=1)
    assert sorted(f.n_voxels for f in features) == [1, 2]
    pair = next(f for f in features if f.n_voxels == 2)
    np.testing.assert_allclose(pair.centroid, [2.0, 2.0, 2.0])  # voxel centres 1.5 and 2.5
    assert pair.n_ions == 20
    labels, features = iso.find_features(field, valid, 0.5, _grid(field.shape), counts, min_voxels=2)
    assert [f.n_voxels for f in features] == [2]
    assert labels[4, 4, 4] == 0 and labels[1, 1, 1] == features[0].label == labels[2, 2, 2]


def test_features_below_the_threshold_and_ion_weighted_centroid():
    field = np.ones((5, 5, 5))
    field[2, 2, 1:3] = 0.0
    counts = np.ones(field.shape, int)
    counts[2, 2, 2] = 3
    _, features = iso.find_features(field, np.ones(field.shape, bool), 0.5, _grid(field.shape), counts, side="below")
    (feature,) = features
    assert feature.side == "below" and feature.n_voxels == 2 and feature.n_ions == 4
    np.testing.assert_allclose(feature.centroid, [2.5, 2.5, (1.5 + 3 * 2.5) / 4])


def test_invalid_voxels_are_neither_side_and_mark_the_edge():
    field = np.zeros((8, 8, 8))
    field[3:5, 3:5, 3:5] = 1.0  # inside, away from everything
    field[3:5, 3:5, 6] = 1.0  # beside an invalid voxel
    valid = np.ones(field.shape, bool)
    valid[3:5, 3:5, 7] = False
    field[~valid] = np.nan
    _, above = iso.find_features(field, valid, 0.5, _grid(field.shape), np.ones(field.shape, int))
    flags = {f.n_voxels: f.touches_edge for f in above}
    assert flags == {8: False, 4: True}
    _, below = iso.find_features(field, valid, 0.5, _grid(field.shape), np.ones(field.shape, int), side="below")
    (outside,) = below
    assert outside.n_voxels == valid.sum() - 12  # the invalid voxels count as neither side
    assert outside.touches_edge  # it reaches the faces of the grid


def test_a_feature_on_a_face_of_the_grid_touches_the_edge():
    field = np.zeros((6, 6, 6))
    field[0:2, 2:4, 2:4] = 1.0
    _, (feature,) = iso.find_features(field, np.ones(field.shape, bool), 0.5, _grid(field.shape), np.ones(field.shape, int))
    assert feature.touches_edge


def test_valid_region_keeps_a_margin_to_the_exterior_but_not_around_holes():
    counts = np.zeros((12, 12, 12))
    counts[2:10, 2:10, 2:10] = 100  # the specimen
    counts[5, 5, 5] = 3  # a hole inside it, below the minimum occupancy
    valid = iso.valid_region(counts, min_counts=30, bin_size=2.0, margin=0.0)
    assert valid.sum() == 8**3 - 1 and not valid[5, 5, 5]
    valid = iso.valid_region(counts, min_counts=30, bin_size=2.0, margin=2.0)  # one voxel layer
    assert valid.sum() == 6**3 - 1
    assert valid[4, 5, 5] and valid[6, 5, 5]  # the hole's neighbours stay
    valid = iso.valid_region(counts, min_counts=30, bin_size=2.0, margin=4.0)  # two layers
    assert valid.sum() == 4**3 - 1


def test_pipeline_applies_the_margin_before_smoothing():
    data = synth.sphere(seed=7, density=10.0)
    kwargs = {"bin_size": 2.0, "min_counts": 30, "sigma": 2.0, "level": 0.6, "min_voxels": 20}
    plain = _pipeline(data.x, data.y, data.z, data.mult, data.event, **kwargs)
    margin = _pipeline(data.x, data.y, data.z, data.mult, data.event, margin=4.0, **kwargs)
    assert margin.valid.sum() < plain.valid.sum()
    assert not (margin.valid & ~plain.valid).any()
    assert np.isnan(margin.field[~margin.valid]).all()


# -- mesh ---------------------------------------------------------------------------------------


def _sphere_field(n=24, centre=(11.3, 12.0, 12.6), bin_size=1.0):
    grid = _grid((n, n, n), bin_size)
    c = [grid.centres(a) for a in range(3)]
    gx, gy, gz = np.meshgrid(*c, indexing="ij")
    radius = np.sqrt((gx - centre[0]) ** 2 + (gy - centre[1]) ** 2 + (gz - centre[2]) ** 2)
    return grid, np.asarray(centre), radius


def test_mesh_vertices_lie_on_the_level_set_in_world_coordinates():
    grid, centre, radius = _sphere_field(bin_size=0.5)
    field = -radius  # above the level inside the sphere
    valid = np.ones(field.shape, bool)
    mesh = isosurface_mesh(field, valid, -4.0, grid)
    r = np.linalg.norm(mesh.vertices - centre, axis=1)
    assert np.abs(r - 4.0).max() < 0.05  # linear interpolation along edges of 0.5 nm
    assert mesh.faces.shape[0] > 100


def test_mesh_of_a_cut_sphere_reaches_at_most_one_cube_into_the_invalid_region():
    """Every triangle has a vertex on an edge between two valid voxels; the others may come from the
    filled invalid voxels, so the surface ends within one cube beyond the last valid voxels."""
    grid, _, radius = _sphere_field()
    field = -radius
    valid = np.ones(field.shape, bool)
    valid[:, :, 13:] = False  # cut the sphere through its middle
    field[~valid] = np.nan
    mesh = isosurface_mesh(field, valid, -5.0, grid)
    assert np.isfinite(mesh.vertices).all()
    index = grid.to_index(*mesh.vertices.T)
    assert index[2].max() <= 13.0 + 1e-9
    between_valid = index[2] <= 12.0 + 1e-9
    assert between_valid[mesh.faces].any(axis=1).all()
    assert (index[2] > 12.0 + 1e-9).any()  # the cubes across the cut are closed
    used = np.unique(mesh.faces)
    assert used.size == mesh.vertices.shape[0]  # unused vertices are dropped


def test_faces_carry_the_label_of_their_feature():
    grid, _, _ = _sphere_field()
    c = [grid.centres(a) for a in range(3)]
    gx, gy, gz = np.meshgrid(*c, indexing="ij")
    field = np.maximum(
        4.0 - np.sqrt((gx - 6) ** 2 + (gy - 12) ** 2 + (gz - 12) ** 2),
        4.0 - np.sqrt((gx - 18) ** 2 + (gy - 12) ** 2 + (gz - 12) ** 2),
    )
    valid = np.ones(field.shape, bool)
    labels, features = iso.find_features(field, valid, 0.0, grid, np.ones(field.shape, int))
    assert len(features) == 2
    mesh = isosurface_mesh(field, valid, 0.0, grid, labels=labels)
    assert set(np.unique(mesh.face_label)) == {f.label for f in features}
    for feature in features:
        centre = mesh.vertices[mesh.faces[mesh.face_label == feature.label]].reshape(-1, 3).mean(axis=0)
        assert np.linalg.norm(centre - feature.centroid) < 0.5


# -- signed distance on the grid ----------------------------------------------------------------


def test_grid_distance_of_a_sphere():
    """Signed distance (positive inside) of points around a sphere of radius 6 on a grid of 1 nm
    voxels against the analytic one, up to 4 voxels from the surface (towards the centre the
    distance has a kink no interpolation follows); `tolerance` in voxels. About 0.05 of it is the
    marching-cubes surface itself, whose triangles lie inside the sphere."""
    grid, centre, radius = _sphere_field(n=28, centre=(13.3, 14.0, 14.6))
    field = 6.0 - radius
    valid = np.ones(field.shape, bool)
    labels, features = iso.find_features(field, valid, 0.0, grid, np.ones(field.shape, int))
    (feature,) = features
    distance = iso.SignedDistance.build(field, valid, 0.0, grid, labels, [feature.label])
    rng = np.random.default_rng(2)
    points = centre + rng.uniform(-10, 10, (2000, 3))
    d = distance.at(*points.T)
    truth = 6.0 - np.linalg.norm(points - centre, axis=1)
    near = np.abs(truth) < 4
    assert near.sum() > 500
    assert np.abs(d - truth)[near].max() < 0.16


def test_grid_distance_to_two_features_is_to_the_nearer_one():
    grid = _grid((40, 20, 20))
    c = [grid.centres(a) for a in range(3)]
    gx, gy, gz = np.meshgrid(*c, indexing="ij")
    r1 = np.sqrt((gx - 10) ** 2 + (gy - 10) ** 2 + (gz - 10) ** 2)
    r2 = np.sqrt((gx - 29) ** 2 + (gy - 10) ** 2 + (gz - 10) ** 2)
    field = np.maximum(5.0 - r1, 4.0 - r2)
    valid = np.ones(field.shape, bool)
    labels, features = iso.find_features(field, valid, 0.0, grid, np.ones(field.shape, int))
    both = [f.label for f in features]
    distance = iso.SignedDistance.build(field, valid, 0.0, grid, labels, both)
    rng = np.random.default_rng(3)
    p = rng.uniform([2, 2, 2], [38, 18, 18], (2000, 3))
    d1 = 5.0 - np.linalg.norm(p - [10, 10, 10], axis=1)
    d2 = 4.0 - np.linalg.norm(p - [29, 10, 10], axis=1)
    # within 3 voxels of a surface: away from the kinks (the sphere centres, the plane between them)
    truth = np.maximum(d1, d2)
    near = np.abs(truth) < 3
    assert np.abs(distance.at(*p.T) - truth)[near].max() < 0.2
    only_second = iso.SignedDistance.build(field, valid, 0.0, grid, labels, [labels[29, 10, 10]])
    near = np.abs(d2) < 3
    assert np.abs(only_second.at(*p.T) - d2)[near].max() < 0.2
    assert (only_second.at(*p.T)[d1 > 0] < -1).all()  # inside the first sphere: outside the second


def _plane_with_an_invalid_voxel():
    """Level set z = 9.5 (index coordinates, 1 nm voxels), inside above it, and one invalid voxel just
    above the crossing: every marching cube around the edge from (10, 10, 9) to (10, 10, 10) has it
    as a corner, but the neighbouring edges cross between two valid voxels."""
    grid = _grid((20, 20, 20))
    field = np.broadcast_to(np.arange(20.0) - 9.5, (20, 20, 20)).copy()
    valid = np.ones(field.shape, bool)
    valid[10, 10, 10] = False
    field[~valid] = np.nan
    return grid, field, valid


def test_mesh_keeps_the_crossings_next_to_an_invalid_voxel():
    grid, field, valid = _plane_with_an_invalid_voxel()
    mesh = isosurface_mesh(field, valid, 0.0, grid)
    index = grid.to_index(*mesh.vertices.T)
    # the invalid voxel is filled from the mean of its neighbours, which closes the plane over it
    assert np.abs(index[2] - 9.5).max() < 1e-9  # the vertices of a plane z = 9.5
    near = (np.abs(index[0] - 10) <= 1 + 1e-9) & (np.abs(index[1] - 10) <= 1 + 1e-9)
    assert near.sum() == 9  # the eight edges around it keep theirs, the ninth is closed


def test_grid_distance_next_to_an_invalid_voxel():
    """Over the invalid voxel the surface is unknown: the distance there runs to the surface left
    around it (at most about one voxel farther than to the plane through it), with the right sign."""
    grid, field, valid = _plane_with_an_invalid_voxel()
    labels, (feature,) = iso.find_features(field, valid, 0.0, grid, np.ones(field.shape, int))
    distance = iso.SignedDistance.build(field, valid, 0.0, grid, labels, [feature.label])
    x = np.array([10.5, 10.9, 11.2, 10.5, 10.5, 14.5])
    y = np.array([10.5, 10.3, 10.6, 10.5, 10.5, 14.5])
    z = np.array([9.2, 9.0, 9.4, 11.0, 12.5, 9.7])
    plane = z - 10.0  # the surface at z = 9.5 in index coordinates, 10.0 nm
    d = distance.at(x, y, z)
    assert (np.sign(d) == np.sign(plane)).all()
    assert (np.abs(d) >= np.abs(plane) - 0.15).all() and (np.abs(d) <= np.abs(plane) + 0.7).all()
    assert abs(d[-1] - plane[-1]) < 0.1  # away from the hole: the plane


def test_grid_distance_in_a_valid_fin_one_voxel_thick():
    """Valid voxels only in the slab x = 10 (index): every marching cube there has an invalid corner,
    but the surface crosses the edges between the slab's valid voxels -- they make the band."""
    grid = _grid((20, 20, 20))
    field = np.broadcast_to(np.arange(20.0) - 9.5, (20, 20, 20)).copy()
    valid = np.zeros(field.shape, bool)
    valid[10] = True
    field[~valid] = np.nan
    labels, (feature,) = iso.find_features(field, valid, 0.0, grid, np.ones(field.shape, int))
    distance = iso.SignedDistance.build(field, valid, 0.0, grid, labels, [feature.label])
    z = np.array([7.3, 9.2, 10.4, 12.6])
    d = distance.at(np.full(4, 10.5), np.full(4, 8.5), z)
    np.testing.assert_allclose(d, z - 10.0, atol=0.1)


def test_grid_distance_at_a_single_valid_voxel_beyond_a_feature():
    """One valid voxel just below the threshold sticks out of a feature into the invalid region: its
    own crossing (to the feature's voxel beside it) is the surface; Newton steps in a neighbourhood
    filled almost entirely from it find nothing, the crossing on the edge must stand in."""
    grid = _grid((12, 12, 12))
    field = np.full((12, 12, 12), np.nan)
    valid = np.zeros(field.shape, bool)
    valid[:, :6, :] = True  # the feature: everything with y index < 6
    field[valid] = 0.5
    valid[6, 6, 6] = True  # the voxel beyond, just below the threshold 0.4
    field[6, 6, 6] = 0.398
    labels, (feature,) = iso.find_features(field, valid, 0.4, grid, np.ones(field.shape, int))
    distance = iso.SignedDistance.build(field, valid, 0.4, grid, labels, [feature.label])
    # the crossing lies on the edge from (6, 5, 6) to (6, 6, 6) at t = 0.1 / 0.102 = 0.98, i.e. at
    # y = 6.48 nm; the rest of the feature's boundary borders invalid voxels, so the point at
    # y = 7.0 nm is 0.52 nm outside
    d = distance.at(np.array([6.5]), np.array([7.0]), np.array([6.5]))
    assert abs(d[0] + 0.52) < 0.1


def test_grid_distance_ignores_the_invalid_region_as_a_surface():
    """A sphere (radius 8) cut by an invalid slab from z = 18 on: inside it, the distance runs to
    what is left of the sphere's surface, not to the cut; points next to the cut are flagged as
    nearest to the cut-off edge of the surface."""
    grid, _, radius = _sphere_field(n=28, centre=(14.0, 14.0, 14.0))
    field = 8.0 - radius
    valid = np.ones(field.shape, bool)
    valid[:, :, 18:] = False
    field[~valid] = np.nan
    labels, (feature,) = iso.find_features(field, valid, 0.0, grid, np.ones(field.shape, int))
    assert feature.touches_edge
    distance = iso.SignedDistance.build(field, valid, 0.0, grid, labels, [feature.label])
    inner = distance.at(np.array([14.0]), np.array([11.0]), np.array([17.0]))
    # 3 off the axis, 1 below the cut: the surface left ends with the last valid cube (centres up
    # to z = 17.5), whose rim lies sqrt(8^2 - 3.5^2) = 7.19 off the axis, so the nearest surface
    # point is on the rim, sqrt((7.19 - 3)^2 + 0.5^2) = 4.22 away; the cut itself is 1 away
    assert abs(inner[0] - 4.22) < 0.2
    # beyond the cut, next to the feature: inside (the side of the nearest valid voxel), no false
    # zero crossing between the feature's voxels and the invalid ones
    beyond = distance.at(np.array([14.0, 14.0]), np.array([14.0, 14.0]), np.array([17.9, 18.6]))
    assert (beyond > 5).all()
    near_cut = distance.cut_at(np.array([14.0, 14.0]), np.array([20.5, 14.0]), np.array([17.5, 10.0]))
    assert near_cut.tolist() == [True, False]


# -- synthetic data and the proxigram -----------------------------------------------------------


def test_synthetic_sphere_has_the_requested_pme_inside_and_outside():
    data = synth.sphere(seed=4)
    inside = np.linalg.norm(data.event_position - data.centre, axis=1)[data.event] < data.radius
    multi = data.mult > 1
    assert abs(multi[inside].mean() - data.pme_inside) < 0.01
    assert abs(multi[~inside].mean() - data.pme_outside) < 0.01
    # ion density the same on both sides (to about 2 %): events inside are fewer, larger
    volume_inside = 4 / 3 * np.pi * data.radius**3
    density_in = inside.sum() / volume_inside
    density_out = (~inside).sum() / (np.prod(data.box) - volume_inside)
    assert abs(density_in / density_out - 1) < 0.03
    assert (np.diff(data.event) >= 0).all() and data.event[0] == 0


@pytest.mark.parametrize("shape", ["sphere", "cylinder"])
def test_proxigram_of_a_synthetic_feature_recovers_the_step(shape):
    """The whole chain on synthetic data: counts -> PME field -> feature -> signed distance ->
    proxigram. Away from the surface (|d| > 1.5 nm) every bin with enough ions agrees with the known
    PME of its side within four of its errors; the ion count per bin follows the shell volume."""
    data = getattr(synth, shape)(seed=5)
    result = _pipeline(
        data.x, data.y, data.z, data.mult, data.event, bin_size=2.0, min_counts=30, sigma=2.0,
        level=(data.pme_inside + data.pme_outside) / 2, side="above", min_voxels=20,
    )  # fmt: skip
    (feature,) = result.features
    assert feature.touches_edge == (shape == "cylinder")
    np.testing.assert_allclose(feature.centroid[:2], data.centre[:2], atol=0.6)
    edges = np.arange(-8.0, 8.0 + 1e-9, 0.5)
    proxigram = _pme_proxigram(result, [feature.label], data.x, data.y, data.z, data.mult, data.event, edges)
    centre = (edges[:-1] + edges[1:]) / 2
    expected = np.where(centre > 0, data.pme_inside, data.pme_outside)
    usable = (np.abs(centre) > 1.5) & (proxigram.n_ions > 500)
    assert usable.sum() > 15
    pull = (proxigram.fraction - expected)[usable] / proxigram.fraction_err[usable]
    assert np.abs(pull).max() < 4
    assert proxigram.fraction[centre > 1.5].min() > proxigram.fraction[centre < -1.5].max()


def test_proxigram_counts_follow_the_shell_volume_of_a_sphere():
    data = synth.sphere(seed=6)
    result = _pipeline(
        data.x, data.y, data.z, data.mult, data.event, bin_size=2.0, min_counts=30, sigma=2.0,
        level=(data.pme_inside + data.pme_outside) / 2, side="above", min_voxels=20,
    )  # fmt: skip
    (feature,) = result.features
    edges = np.arange(-6.0, 6.0 + 1e-9, 1.0)
    proxigram = _pme_proxigram(result, [feature.label], data.x, data.y, data.z, data.mult, data.event, edges)
    # the radius of the surface found (smoothing pulls a convex surface in by about sigma^2 / R)
    mesh = _mesh_of(result).select([feature.label])
    radius = np.linalg.norm(mesh.vertices - data.centre, axis=1).mean()
    assert abs(radius - data.radius) < 0.6
    r = radius - edges  # positive distance is inside: smaller radius
    shell = 4 / 3 * np.pi * (r[:-1] ** 3 - r[1:] ** 3)
    density = data.x.size / np.prod(data.box)
    ratio = proxigram.n_ions / (density * shell)
    assert np.abs(ratio - 1).max() < 0.12


# -- additions for the app (step 2) ---------------------------------------------------------------


def test_feature_volume_and_mean_value_inside():
    """`volume_nm3` is the voxel count times the voxel volume; `mean_inside` the feature's own ratio
    of the two counts (the ions of multiple events, or of the target species, over all counted
    ions of its voxels), not a mean of the voxel ratios."""
    field = np.zeros((6, 6, 6))
    field[2, 2, 2:4] = 1.0
    counts = np.full(field.shape, 10.0)
    counts[2, 2, 3] = 30.0
    numerator = np.zeros(field.shape)
    numerator[2, 2, 2] = 10.0  # ratio 1.0
    numerator[2, 2, 3] = 0.0  # ratio 0.0
    _, (feature,) = iso.find_features(field, np.ones(field.shape, bool), 0.5, _grid(field.shape, 2.0), counts,
                                      numerator_volume=numerator)  # fmt: skip
    assert feature.volume_nm3 == 2 * 8.0
    assert feature.mean_inside == pytest.approx(10.0 / 40.0)
    _, (plain,) = iso.find_features(field, np.ones(field.shape, bool), 0.5, _grid(field.shape, 2.0), counts)
    assert np.isnan(plain.mean_inside)


def test_field_without_margin_is_the_plane_modes_field_bit_for_bit():
    """Without a margin the isosurface mode's field is the plane mode's: the same ratio of the same
    counts (`multiplicity_volume_from_counts`), the same smoothing (`smooth_volume`)."""
    from lime_apt.analysis.interface import smooth_volume
    from lime_apt.analysis.multiplicity import multiplicity_volume_from_counts

    data = synth.sphere(seed=8, density=10.0)
    counts = multiplicity_counts(data.x, data.y, data.z, data.mult, 2.0)
    for sigma in (None, 2.0):
        field, valid = iso.isosurface_field(counts.multi_volume, counts.count_volume, 30, 2.0, sigma, 0.0)
        plane = multiplicity_volume_from_counts(counts, 30).pme_volume
        if sigma:
            plane = smooth_volume(plane, sigma, 2.0)
        np.testing.assert_array_equal(field, plane)
        np.testing.assert_array_equal(valid, np.isfinite(plane))


def test_concentration_field_and_both_proxigram_quantities_on_a_synthetic_sphere():
    """Concentration as the field (issue #109 left it unmeasured): a sphere whose ions are of the
    target species with probability 0.7 inside and 0.2 outside (10 % unranged everywhere), and whose
    PME is 0.8 inside and 0.4 outside. The concentration feature is the sphere; across its surface
    the concentration proxigram gives 0.7 / 0.2 and the PME proxigram 0.8 / 0.4, away from the
    surface, within four errors."""
    data = synth.sphere(seed=9)
    species = synth.with_species(data, seed=9)
    counts = concentration_counts(data.x, data.y, data.z, species, 0, 2.0)
    field, valid = iso.isosurface_field(counts.target_volume, counts.count_volume, 30, 2.0, 2.0, 0.0)
    grid = iso.Grid((counts.x_edges, counts.y_edges, counts.z_edges))
    labels, features = iso.find_features(field, valid, 0.45, grid, counts.count_volume, "above", 20,
                                         numerator_volume=counts.target_volume)  # fmt: skip
    (feature,) = features
    np.testing.assert_allclose(feature.centroid, data.centre, atol=0.6)
    assert 0.6 < feature.mean_inside < 0.72
    distance = iso.SignedDistance.build(field, valid, 0.45, grid, labels, [feature.label])
    edges = np.arange(-8.0, 8.0 + 1e-9, 0.5)
    centre = (edges[:-1] + edges[1:]) / 2
    usable_side = np.abs(centre) > 1.5
    conc = iso.concentration_feature_proxigram(distance, data.x, data.y, data.z, species, 0, edges, event=data.event)
    pme = iso.multiplicity_feature_proxigram(distance, data.x, data.y, data.z, data.mult, edges, event=data.event)
    for proxigram, inside, outside in ((conc, 0.7, 0.2), (pme, data.pme_inside, data.pme_outside)):
        usable = usable_side & (proxigram.n_ions > 500)
        assert usable.sum() > 15
        expected = np.where(centre > 0, inside, outside)
        pull = (proxigram.fraction - expected)[usable] / proxigram.fraction_err[usable]
        assert np.abs(pull).max() < 4
    ranged = (species >= 0).sum()
    assert conc.n_ions.sum() < pme.n_ions.sum() <= data.x.size  # the ranged ions only
    assert conc.n_ions.sum() <= ranged


def test_proxigram_without_the_cut_edge_drops_only_ions_near_it():
    data = synth.cylinder(seed=10, density=10.0)
    result = _pipeline(data.x, data.y, data.z, data.mult, data.event, bin_size=2.0, min_counts=30, sigma=2.0,
                       level=0.6, min_voxels=20)  # fmt: skip
    (feature,) = result.features
    edges = np.arange(-8.0, 8.0 + 1e-9, 0.5)
    every = _pme_proxigram(result, [feature.label], data.x, data.y, data.z, data.mult, data.event, edges)
    inner = _pme_proxigram(result, [feature.label], data.x, data.y, data.z, data.mult, data.event, edges, exclude_cut=True)
    assert (inner.n_ions <= every.n_ions).all()
    assert 0 < inner.n_ions.sum() < every.n_ions.sum()
    # the cylinder runs through the whole box: what is dropped lies within reach of its cut ends
    distance = result.signed_distance([feature.label])
    cut = distance.cut_at(data.x, data.y, data.z)
    z = np.asarray(data.z)
    assert cut.any() and np.minimum(z[cut], data.box[2] - z[cut]).max() < 16


def test_signed_distance_and_proxigram_stop_when_cancelled():
    import threading

    from lime_apt.core.pairs import Cancelled

    data = synth.sphere(seed=11, density=5.0)
    result = _pipeline(data.x, data.y, data.z, data.mult, data.event, bin_size=2.0, min_counts=10, sigma=2.0,
                       level=0.6, min_voxels=20)  # fmt: skip
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        iso.SignedDistance.build(result.field, result.valid, 0.6, result.grid, result.labels, [1], cancel=cancel)
    distance = result.signed_distance([1])
    edges = np.arange(-8.0, 8.0 + 1e-9, 0.5)
    with pytest.raises(Cancelled):
        iso.multiplicity_feature_proxigram(distance, data.x, data.y, data.z, data.mult, edges, event=data.event, cancel=cancel)


def test_valid_ion_mask_looks_up_the_voxel_of_every_ion_and_keeps_ions_outside_the_grid():
    """Voxels [i, i+1) of a 2 x 2 x 2 grid; two of them invalid. An ion on a voxel's lower edge belongs
    to that voxel, the upper edge of the grid to the last one, an ion outside the grid is kept."""
    edges = np.array([0.0, 1.0, 2.0])
    valid = np.ones((2, 2, 2), bool)
    valid[0, 0, 0] = valid[1, 1, 1] = False
    mask = iso.valid_ion_mask(iso.Grid((edges, edges, edges)), valid)
    points = np.array([
        [0.5, 0.5, 0.5],   # voxel (0,0,0): invalid
        [1.5, 1.5, 1.5],   # voxel (1,1,1): invalid
        [1.5, 0.5, 0.5],   # voxel (1,0,0): valid
        [0.0, 0.0, 0.0],   # lower edge of the grid: voxel (0,0,0)
        [2.0, 2.0, 2.0],   # upper edge of the grid: voxel (1,1,1)
        [1.0, 0.5, 0.5],   # edge between voxels: the upper one, (1,0,0), valid
        [5.0, 5.0, 5.0],   # outside the grid: kept
        [-3.0, 0.5, 0.5],  # outside the grid: kept
    ])  # fmt: skip
    keep = mask(points[:, 0], points[:, 1], points[:, 2])
    assert keep.tolist() == [False, False, True, False, False, True, True, True]
