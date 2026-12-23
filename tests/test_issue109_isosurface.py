"""Prototype of the isosurface mode (issue #109, step 1, `studies/issue109_isosurface/`): what only the
prototype has -- the exact distance to the triangles and the two grid methods the app does not use
("binary", "mesh") -- and the check that the app's modules give the prototype's numbers bit for bit.

The tests of what moved into the app are in `tests/test_isosurface.py`. The study's modules are
loaded from their files, as `test_sector_bound.py` loads its study's code.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import synthetic_isosurface

STUDY = Path(__file__).resolve().parents[1] / "studies" / "issue109_isosurface"


def _load(name: str):
    key = f"lime_study_issue109_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, STUDY / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


iso = _load("isosurface")


def _grid(shape, bin_size=1.0):
    return iso.Grid(tuple(np.arange(n + 1) * bin_size for n in shape))


def _sphere_field(n=24, centre=(11.3, 12.0, 12.6), bin_size=1.0):
    grid = _grid((n, n, n), bin_size)
    c = [grid.centres(a) for a in range(3)]
    gx, gy, gz = np.meshgrid(*c, indexing="ij")
    radius = np.sqrt((gx - centre[0]) ** 2 + (gy - centre[1]) ** 2 + (gz - centre[2]) ** 2)
    return grid, np.asarray(centre), radius


# -- exact distance to triangles ----------------------------------------------------------------


def test_closest_point_on_a_triangle_in_every_region():
    a, b, c = np.array([0.0, 0, 0]), np.array([2.0, 0, 0]), np.array([0.0, 2, 0])
    points = np.array([
        [0.5, 0.5, 3.0],  # above the face
        [-1.0, -1.0, 0.0],  # vertex a
        [3.0, -1.0, 1.0],  # vertex b
        [1.0, -2.0, 0.0],  # edge ab
        [2.0, 2.0, 0.0],  # edge bc
        [-1.0, 1.0, -1.0],  # edge ca
    ])  # fmt: skip
    expected = np.array([[0.5, 0.5, 0], a, b, [1.0, 0, 0], [1.0, 1.0, 0], [0.0, 1.0, 0]])
    n = points.shape[0]
    q = iso.closest_points_on_triangles(points, np.tile(a, (n, 1)), np.tile(b, (n, 1)), np.tile(c, (n, 1)))
    np.testing.assert_allclose(q, expected, atol=1e-12)


def test_mesh_distance_equals_the_brute_force_minimum():
    grid, _, radius = _sphere_field(n=16, centre=(7.7, 8.1, 8.4))
    mesh = iso.isosurface_mesh(-radius, np.ones(radius.shape, bool), -4.5, grid)
    rng = np.random.default_rng(1)
    points = rng.uniform(-2, 18, (300, 3))
    distance, closest = iso.mesh_distance(points, mesh.vertices, mesh.faces)
    tri = mesh.vertices[mesh.faces]
    brute = np.empty(points.shape[0])
    for i, p in enumerate(points):
        q = iso.closest_points_on_triangles(np.tile(p, (tri.shape[0], 1)), tri[:, 0], tri[:, 1], tri[:, 2])
        brute[i] = np.linalg.norm(q - p, axis=1).min()
    np.testing.assert_allclose(distance, brute, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(closest - points, axis=1), distance, atol=1e-12)


# -- the grid methods the app does not use -------------------------------------------------------


@pytest.mark.parametrize("method, tolerance", [("binary", 0.6), ("mesh", 0.16)])
def test_grid_distance_of_a_sphere(method, tolerance):
    """Signed distance (positive inside) of points around a sphere of radius 6 on a grid of 1 nm
    voxels against the analytic one, up to 4 voxels from the surface (towards the centre the
    distance has a kink no interpolation follows); `tolerance` in voxels. About 0.05 of it is the
    marching-cubes surface itself, whose triangles lie inside the sphere."""
    grid, centre, radius = _sphere_field(n=28, centre=(13.3, 14.0, 14.6))
    field = 6.0 - radius
    valid = np.ones(field.shape, bool)
    labels, features = iso.find_features(field, valid, 0.0, grid, np.ones(field.shape, int))
    (feature,) = features
    distance = iso.SignedDistance.build(field, valid, 0.0, grid, labels, [feature.label], method=method)
    rng = np.random.default_rng(2)
    points = centre + rng.uniform(-10, 10, (2000, 3))
    d = distance.at(*points.T)
    truth = 6.0 - np.linalg.norm(points - centre, axis=1)
    near = np.abs(truth) < 4
    assert near.sum() > 500
    assert np.abs(d - truth)[near].max() < tolerance


# -- the app against the prototype ----------------------------------------------------------------


@pytest.mark.parametrize("shape, margin", [("sphere", 0.0), ("sphere", 4.0), ("cylinder", 4.0)])
def test_app_modules_give_the_prototypes_numbers_bit_for_bit(shape, margin):
    """`lime_apt.analysis.isosurface` (with the app's marching cubes, `lime_apt.app._isosurface_mesh`)
    took the prototype's functions over unchanged: on the same synthetic data the field, the valid
    region, the features, the surface, the signed distance and the proxigram are equal bit for bit."""
    pytest.importorskip("pyqtgraph")
    from lime_apt.analysis import isosurface as app_iso
    from lime_apt.app._isosurface_mesh import isosurface_mesh

    data = getattr(synthetic_isosurface, shape)(seed=12, density=10.0)
    level = (data.pme_inside + data.pme_outside) / 2
    old = iso.run_pipeline(data.x, data.y, data.z, data.mult, data.event, bin_size=2.0, min_counts=30, sigma=2.0,
                           level=level, side="above", min_voxels=10, margin=margin)  # fmt: skip
    counts = old.counts
    field, valid = app_iso.isosurface_field(counts.multi_volume, counts.count_volume, 30, 2.0, 2.0, margin)
    np.testing.assert_array_equal(field, old.field)
    np.testing.assert_array_equal(valid, old.valid)
    grid = app_iso.Grid(old.grid.edges)
    labels, features = app_iso.find_features(field, valid, level, grid, counts.count_volume, "above", 10)
    np.testing.assert_array_equal(labels, old.labels)
    assert len(features) == len(old.features) > 0
    for new_feature, old_feature in zip(features, old.features, strict=True):
        for name in ("label", "side", "n_voxels", "n_ions", "edge_voxels", "touches_edge"):
            assert getattr(new_feature, name) == getattr(old_feature, name)
        np.testing.assert_array_equal(new_feature.centroid, old_feature.centroid)
        np.testing.assert_array_equal(new_feature.bbox[0], old_feature.bbox[0])
        np.testing.assert_array_equal(new_feature.bbox[1], old_feature.bbox[1])
    old_mesh, new_mesh = old.mesh(), isosurface_mesh(field, valid, level, grid, labels=labels)
    np.testing.assert_array_equal(new_mesh.vertices, old_mesh.vertices)
    np.testing.assert_array_equal(new_mesh.faces, old_mesh.faces)
    np.testing.assert_array_equal(new_mesh.face_label, old_mesh.face_label)
    selected = [f.label for f in features]
    old_distance = old.signed_distance(selected, "gradient")
    new_distance = app_iso.SignedDistance.build(field, valid, level, grid, labels, selected, "above")
    for name in ("values", "cut", "band", "valid"):
        np.testing.assert_array_equal(getattr(new_distance, name), getattr(old_distance, name))
    assert new_distance.passes == old_distance.passes
    edges = np.arange(-10.0, 10.0 + 1e-9, 0.5)
    for exclude_cut in (False, True):
        old_p = iso.proxigram(old, selected, data.x, data.y, data.z, data.mult, data.event, edges,
                              distance=old_distance, exclude_cut=exclude_cut)  # fmt: skip
        new_p = app_iso.multiplicity_feature_proxigram(new_distance, data.x, data.y, data.z, data.mult, edges,
                                                       event=data.event, exclude_cut=exclude_cut)  # fmt: skip
        for name in ("edges", "fraction", "n_ions", "fraction_err"):
            np.testing.assert_array_equal(getattr(new_p, name), getattr(old_p, name))
