"""Prototype of the isosurface mode of the interface view (issue #109, step 1; not part of the app).

The plane mode (`lime_apt.analysis.interface`) finds the grid-edge crossings of the PME at a
threshold and fits one plane through them. This prototype keeps the surface itself:

1. **Field and valid region** (`run_pipeline`): the voxel counts and the PME field exactly as the
   interface view builds them (`multiplicity_counts`, `multiplicity_volume_from_counts`, optional
   `smooth_volume`). A voxel is *valid* where the field is finite, i.e. it holds at least
   `min_counts` ions (`smooth_volume` keeps the NaN of the unsmoothed field). Invalid voxels --
   outside the specimen, or too few ions to give a PME -- are on neither side of the threshold: they
   are in no feature, and no surface runs through a cube with an invalid corner.
2. **Features** (`find_features`): connected regions of valid voxels at or above (`side="above"`)
   or below the threshold, labelled with 26-connectivity (`scipy.ndimage.label`). With 26-connectivity
   all same-side corners of one marching cube belong to the same feature, so every triangle of the
   surface has exactly one feature. A feature next to an invalid voxel or on a face of the grid
    `touches_edge`: its surface is cut off there.
3. **Surface** (`isosurface_mesh`): marching cubes (`pyqtgraph.functions.isosurface`) on the field
   with the invalid voxels filled from their valid neighbours; a triangle is kept if a vertex of it
   lies on a grid edge between two valid voxels (a crossing the data show), and carries the label of
   its feature.
4. **Signed distance** (`SignedDistance`): positive inside the selected feature(s), on a grid of the
   voxel size, trilinearly interpolated to the ions. Three ways to fill the grid:
   `"binary"` -- Euclidean distance transforms of the feature's voxels and of the valid voxels on the
   other side, less half a voxel; `"mesh"` -- exact distance to the triangles for the voxels at the
   surface, carried to every other voxel through the nearest such voxel (the feature transform of
   `distance_transform_edt`); `"gradient"` -- the same, but the closest surface point of a voxel at
   the surface is found by Newton steps on the trilinear field instead of the triangles (needs no
   mesh and no `scipy.spatial`).
5. **Proxigram** (`proxigram`): the ions binned by that distance, with the same counts and error over
   events as the plane mode (`lime_apt.analysis.interface.proxigram_one_pass`).

`mesh_distance` is the exact distance to the triangles (a k-d tree over their centroids, every
triangle that can be nearest checked exactly); the study uses it as the reference for the grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dataclass_field

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    label,
    map_coordinates,
    uniform_filter,
)

from lime_apt.analysis.interface import (
    proxigram_blocks,
    proxigram_one_pass,
    smooth_volume,
)
from lime_apt.analysis.multiplicity import (
    MultiplicityCounts,
    MultiplicityProxigram,
    multiplicity_counts,
    multiplicity_volume_from_counts,
)

SIDES = ("above", "below")
_CUBE_CORNERS = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]


# -- grid -----------------------------------------------------------------------------------------


@dataclass
class Grid:
    """A regular grid of cubic voxels given by its bin edges (nm) along x, y and z. Voxel values
    sit at the voxel centres; index coordinates count voxel centres (0 is the first centre)."""

    edges: tuple[np.ndarray, np.ndarray, np.ndarray]

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(e.size - 1 for e in self.edges)

    @property
    def bin_size(self) -> float:
        return float(self.edges[0][1] - self.edges[0][0])

    def centres(self, axis: int) -> np.ndarray:
        e = self.edges[axis]
        return (e[:-1] + e[1:]) / 2

    def to_index(self, x, y, z) -> np.ndarray:
        """`(3, n)` index coordinates of points given in nm."""
        h = self.bin_size
        return np.stack([(np.asarray(v, dtype=np.float64) - e[0]) / h - 0.5 for v, e in zip((x, y, z), self.edges)])

    def to_world(self, index: np.ndarray) -> np.ndarray:
        """Points `(n, 3)` in index coordinates to nm."""
        origin = np.array([e[0] for e in self.edges])
        return origin + (np.asarray(index, dtype=np.float64) + 0.5) * self.bin_size

    def centres_world(self, voxels: np.ndarray) -> np.ndarray:
        """Centres (nm) of the voxels with flat indices `voxels`, shape `(n, 3)`."""
        return self.to_world(np.stack(np.unravel_index(voxels, self.shape), axis=-1))


# -- features -------------------------------------------------------------------------------------


@dataclass
class Feature:
    """One connected region of valid voxels on one side of the threshold.

    `n_ions` is the ion count of its voxels (`count_volume`), `centroid` their ion-weighted centre
    (nm), `edge_voxels` how many of its voxels lie next to an invalid voxel or on a face of the grid
    (26-neighbourhood), `touches_edge` whether there is any. `bbox` is `(lowest, highest)` voxel
    centre (nm)."""

    label: int
    side: str
    n_voxels: int
    n_ions: int
    centroid: np.ndarray
    edge_voxels: int
    touches_edge: bool
    bbox: tuple[np.ndarray, np.ndarray]


def valid_region(count_volume: np.ndarray, min_counts: int, bin_size: float, margin: float = 0.0) -> np.ndarray:
    """Voxels whose PME counts: at least `min_counts` ions, and more than `margin` nm (voxel centre to
    voxel centre) from the exterior.

    The exterior is the region below `min_counts` connected to a face of the grid -- outside the
    specimen. Any other region below `min_counts` is a hole inside the specimen: invalid, but no
    margin is kept around it. The margin leaves out the shell under the specimen's surface, whose
    PME differs from the inside (on the layer boundary by -0.14 in the outer 2 nm, -0.07 at 2-4 nm):
    without it an isosurface wraps the specimen."""
    low = np.asarray(count_volume) < min_counts
    if margin <= 0:
        return ~low
    labels, _ = label(low)
    faces = [labels[0], labels[-1], labels[:, 0], labels[:, -1], labels[:, :, 0], labels[:, :, -1]]
    border = np.unique(np.concatenate([f.ravel() for f in faces]))
    exterior = np.isin(labels, border[border > 0])
    if not exterior.any():  # the specimen fills the grid: the outside of the grid is the exterior
        exterior = np.pad(np.zeros(low.shape, bool), 1, constant_values=True)
        depth = distance_transform_edt(~exterior)[1:-1, 1:-1, 1:-1]
    else:
        depth = distance_transform_edt(~exterior)
    return ~low & (depth * bin_size > margin + 1e-9)


def side_mask(field: np.ndarray, valid: np.ndarray, level: float, side: str) -> np.ndarray:
    """Valid voxels on `side` of `level`: at or above it, or below it (as marching cubes splits)."""
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}")
    with np.errstate(invalid="ignore"):
        return valid & ((field >= level) if side == "above" else (field < level))


def edge_mask(valid: np.ndarray) -> np.ndarray:
    """Voxels with an invalid voxel, or the outside of the grid, in their 26-neighbourhood."""
    outside = np.pad(~valid, 1, constant_values=True)
    return binary_dilation(outside, structure=np.ones((3, 3, 3), bool))[1:-1, 1:-1, 1:-1]


def find_features(
    field: np.ndarray,
    valid: np.ndarray,
    level: float,
    grid: Grid,
    count_volume: np.ndarray,
    side: str = "above",
    min_voxels: int = 1,
    connectivity: int = 26,
) -> tuple[np.ndarray, list[Feature]]:
    """Label the connected regions on `side` of `level` and describe them.

    Returns `labels` (int32, 0 outside every feature, features numbered 1..n by size, largest first)
    and the `Feature`s in that order. Regions of fewer than `min_voxels` voxels are dropped (label 0).
    `connectivity` 26 (default: corners count) or 6 (faces only)."""
    region = side_mask(field, valid, level, side)
    structure = np.ones((3, 3, 3), bool) if connectivity == 26 else None
    raw, n = label(region, structure=structure)
    if n == 0:
        return np.zeros(field.shape, np.int32), []
    sizes = np.bincount(raw.ravel(), minlength=n + 1)
    sizes[0] = 0
    order = np.argsort(-sizes[1:], kind="stable") + 1
    order = order[sizes[order] >= min_voxels]
    relabel = np.zeros(n + 1, np.int32)
    relabel[order] = np.arange(1, order.size + 1, dtype=np.int32)
    labels = relabel[raw]
    m = order.size
    flat = labels.ravel()
    counts = np.asarray(count_volume, dtype=np.float64).ravel()
    n_voxels = np.bincount(flat, minlength=m + 1)
    n_ions = np.bincount(flat, weights=counts, minlength=m + 1)
    centres = [grid.centres(a) for a in range(3)]
    index = np.indices(field.shape)
    features = []
    edge_count = np.bincount(flat[edge_mask(valid).ravel()], minlength=m + 1)
    weighted = [np.bincount(flat, weights=counts * centres[a][index[a].ravel()], minlength=m + 1) for a in range(3)]
    plain = [np.bincount(flat, weights=centres[a][index[a].ravel()], minlength=m + 1) for a in range(3)]
    for k in range(1, m + 1):
        if n_ions[k] > 0:
            centroid = np.array([w[k] / n_ions[k] for w in weighted])
        else:
            centroid = np.array([p[k] / n_voxels[k] for p in plain])
        where = np.nonzero(labels == k)
        lo = np.array([centres[a][where[a].min()] for a in range(3)])
        hi = np.array([centres[a][where[a].max()] for a in range(3)])
        features.append(
            Feature(k, side, int(n_voxels[k]), int(n_ions[k]), centroid, int(edge_count[k]), bool(edge_count[k]), (lo, hi))
        )
    return labels, features


# -- surface --------------------------------------------------------------------------------------


@dataclass
class Mesh:
    """Triangles of the isosurface: `vertices` (nm, `(nv, 3)`), `faces` (`(nf, 3)` vertex indices),
    `face_label` the feature of each triangle (0: none, e.g. a feature below the minimum size)."""

    vertices: np.ndarray
    faces: np.ndarray
    face_label: np.ndarray

    def select(self, labels) -> Mesh:
        keep = np.isin(self.face_label, list(labels))
        used, faces = np.unique(self.faces[keep], return_inverse=True)
        return Mesh(self.vertices[used], faces.reshape(-1, 3), self.face_label[keep])


def fill_invalid(field: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """`field` with every invalid voxel set to the mean of its valid 26-neighbours, or, where it has
    none, to the value of its nearest valid voxel.

    The mean first, because next to a single invalid voxel several valid voxels are equally near and
    the nearest one is an arbitrary choice: taking the one from the other side of a surface turned
    the sign of the voxel over the surface (a point 1 nm inside came out 0.35 nm inside)."""
    field = np.asarray(field, dtype=np.float64)
    if valid.all():
        return field
    values = np.where(valid, field, 0.0)
    weight = uniform_filter(valid.astype(np.float64), size=3, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = uniform_filter(values, size=3, mode="constant") / weight
    index = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    nearest = field[tuple(index)]
    return np.where(valid, field, np.where(weight > 1e-9, mean, nearest))


def _cube_all(mask: np.ndarray) -> np.ndarray:
    n = mask.shape
    out = np.ones(tuple(s - 1 for s in n), bool)
    for i, j, k in _CUBE_CORNERS:
        out &= mask[i : n[0] - 1 + i, j : n[1] - 1 + j, k : n[2] - 1 + k]
    return out


def _cube_any(mask: np.ndarray) -> np.ndarray:
    n = mask.shape
    out = np.zeros(tuple(s - 1 for s in n), bool)
    for i, j, k in _CUBE_CORNERS:
        out |= mask[i : n[0] - 1 + i, j : n[1] - 1 + j, k : n[2] - 1 + k]
    return out


def _cube_max(values: np.ndarray) -> np.ndarray:
    n = values.shape
    out = np.zeros(tuple(s - 1 for s in n), values.dtype)
    for i, j, k in _CUBE_CORNERS:
        np.maximum(out, values[i : n[0] - 1 + i, j : n[1] - 1 + j, k : n[2] - 1 + k], out=out)
    return out


_settings_isolated = False


def marching_cubes(volume: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """`pyqtgraph.functions.isosurface`: vertices in index coordinates and faces. Imported on first
    use; importing pyqtgraph imports Qt, so the settings of this process are isolated first
    (`isolate_settings`), as every study script touching Qt does."""
    global _settings_isolated
    from pyqtgraph.functions import isosurface

    from lime_apt.app._settings_common import isolate_settings

    if not _settings_isolated:
        isolate_settings()
        _settings_isolated = True
    return isosurface(np.ascontiguousarray(volume, dtype=np.float64), level)


def isosurface_mesh(
    field: np.ndarray, valid: np.ndarray, level: float, grid: Grid, labels: np.ndarray | None = None
) -> Mesh:
    """Marching cubes of `field` at `level`, without the surface the invalid voxels make up.

    Invalid voxels are filled first (`fill_invalid`; pyqtgraph turns a NaN corner into NaN
    vertices). Every vertex lies on a grid edge between two voxel centres. A triangle is kept if at
    least one of its vertices lies on an edge between two valid voxels -- a crossing that the data
    show; its other vertices may come from the filling, but reach at most one cube into the invalid
    region. Every crossing between two valid voxels is thus covered, the same set of crossings the
    grid distance uses (`SignedDistance`). (Dropping every cube with an invalid corner also drops
    crossings between two valid voxels and leaves a sign change without a surface next to every
    invalid voxel; dropping every triangle with one filled vertex leaves gaps there too.) Each
    triangle's cube is the one around its centroid; with `labels` (from `find_features`,
    26-connectivity), `face_label` is the feature of the cube's same-side corners."""
    vertices, faces = marching_cubes(fill_invalid(field, valid), level)
    if faces.shape[0] == 0:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.int32))
    upper = np.array(field.shape) - 1
    lo = np.floor(vertices + 1e-9).astype(np.int64)
    hi = lo + (vertices - lo > 1e-9)
    lo, hi = np.clip(lo, 0, upper), np.clip(hi, 0, upper)
    vertex_ok = valid[tuple(lo.T)] & valid[tuple(hi.T)]
    keep = vertex_ok[faces].any(axis=1)
    faces = faces[keep]
    cube = np.clip(np.floor(vertices[faces].mean(axis=1)).astype(np.int64), 0, upper - 1)
    face_label = (_cube_max(labels)[tuple(cube.T)] if labels is not None else np.zeros(faces.shape[0])).astype(np.int32)
    used, faces = np.unique(faces, return_inverse=True)
    return Mesh(grid.to_world(vertices[used]), faces.reshape(-1, 3).astype(np.int64), face_label)


def write_ply(path, mesh: Mesh) -> None:
    """The mesh as binary PLY (little endian): vertices as float32 x, y, z in nm, faces as three
    int32 vertex indices and the int32 feature label of each triangle. Readable by ParaView,
    MeshLab, Blender and the like."""
    lines = [
        "ply",
        "format binary_little_endian 1.0",
        "comment isosurface of the local PME, coordinates in nm",
        f"element vertex {mesh.vertices.shape[0]}",
        "property float x",
        "property float y",
        "property float z",
        f"element face {mesh.faces.shape[0]}",
        "property list uchar int vertex_indices",
        "property int feature",
        "end_header",
    ]
    header = "".join(line + chr(10) for line in lines)
    faces = np.empty(mesh.faces.shape[0], dtype=[("n", "u1"), ("i", "<i4", 3), ("feature", "<i4")])
    faces["n"] = 3
    faces["i"] = mesh.faces
    faces["feature"] = mesh.face_label
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(np.ascontiguousarray(mesh.vertices, dtype="<f4").tobytes())
        f.write(faces.tobytes())


# -- exact distance to triangles ------------------------------------------------------------------


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def closest_points_on_triangles(p, a, b, c) -> np.ndarray:
    """Closest point to each `p[i]` on triangle `(a[i], b[i], c[i])` (Ericson, Real-Time Collision
    Detection, 5.1.5), vectorised. All arrays `(n, 3)`."""
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = 1.0 / (va + vb + vc)
        q = a + ab * (vb * denom)[:, None] + ac * (vc * denom)[:, None]  # inside the face
        w_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        on_bc = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
        q = np.where(on_bc[:, None], b + (c - b) * w_bc[:, None], q)
        w_ac = d2 / (d2 - d6)
        on_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        q = np.where(on_ac[:, None], a + ac * w_ac[:, None], q)
        q = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, q)
        v_ab = d1 / (d1 - d3)
        on_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        q = np.where(on_ab[:, None], a + ab * v_ab[:, None], q)
        q = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, q)
        q = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, q)
    return q


def mesh_distance(points: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact unsigned distance of `points` `(n, 3)` to the triangle mesh, and the closest points.

    A k-d tree over the triangle centroids gives the nearest centroid at `d0`; the nearest triangle
    is no farther than `d0`, so its centroid lies within `d0 + R` (R: the largest centroid-to-vertex
    distance of any triangle), and every triangle with a centroid in that ball is checked exactly.
    Triangles of zero area are left out (their edges are those of their neighbours)."""
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=np.float64)
    tri = vertices[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    tri = tri[area > 1e-12 * max(area.max(), 1e-300)]
    centroid = tri.mean(axis=1)
    reach = np.linalg.norm(tri - centroid[:, None, :], axis=2).max()
    tree = cKDTree(centroid)
    d0, _ = tree.query(points, workers=-1)
    candidates = tree.query_ball_point(points, d0 * (1 + 1e-9) + reach + 1e-9, workers=-1)
    lengths = np.fromiter((len(c) for c in candidates), np.int64, len(candidates))
    owner = np.repeat(np.arange(points.shape[0]), lengths)
    which = np.concatenate([np.asarray(c, np.int64) for c in candidates])
    q = closest_points_on_triangles(points[owner], tri[which, 0], tri[which, 1], tri[which, 2])
    d = np.linalg.norm(q - points[owner], axis=1)
    order = np.lexsort((d, owner))
    first = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    best = order[first]
    return d[best], q[best]


# -- signed distance on the grid ------------------------------------------------------------------


def _trilinear(volume: np.ndarray, index: np.ndarray) -> np.ndarray:
    return map_coordinates(volume, index, order=1, mode="nearest")


def _edge_crossings(g: np.ndarray, inside: np.ndarray, opposite: np.ndarray, band: np.ndarray):
    """For each voxel of `band` (flat indices), the nearest point where `g` crosses 0 on a grid edge
    from it to a 6-neighbour on the other side (`inside` against `opposite`), linear between the
    two voxel values, in index coordinates; and whether it has such an edge. Returns `(points
    (3, nb), has (nb,))`."""
    shape = g.shape
    position = np.full(g.size, -1, np.int64)
    position[band] = np.arange(band.size)
    owners, distances, points = [], [], []
    for axis in range(3):
        a = tuple(slice(None, -1) if c == axis else slice(None) for c in range(3))
        b = tuple(slice(1, None) if c == axis else slice(None) for c in range(3))
        cross = (inside[a] & opposite[b]) | (opposite[a] & inside[b])
        start = np.stack(np.nonzero(cross))  # index of the lower end, in the sliced = full grid
        end = start.copy()
        end[axis] += 1
        ga, gb = g[tuple(start)], g[tuple(end)]
        t = ga / (ga - gb)
        point = start.astype(np.float64)
        point[axis] += t
        for voxel, distance in ((start, t), (end, 1 - t)):
            k = position[np.ravel_multi_index(tuple(voxel), shape)]
            m = k >= 0
            owners.append(k[m])
            distances.append(distance[m])
            points.append(point[:, m])
    has = np.zeros(band.size, bool)
    result = np.zeros((3, band.size))
    if owners:
        owner = np.concatenate(owners)
        distance = np.concatenate(distances)
        point = np.concatenate(points, axis=1)
        order = np.lexsort((distance, owner))
        first = order[np.r_[True, owner[order][1:] != owner[order][:-1]]] if owner.size else order
        has[owner[first]] = True
        result[:, owner[first]] = point[:, first]
    return result, has


_NEIGHBOURS = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]


def _refine_owners(which: np.ndarray, closest_index: np.ndarray, passes: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Distance (in voxels) of every voxel centre to the surface point of its owner `which` (a band
    voxel), after up to `passes` rounds in which each voxel takes over the owner of a 26-neighbour
    whose surface point is nearer to it.

    The feature transform gives every voxel its nearest *band voxel*; that voxel's surface point is
    not the nearest surface point of the voxel, but lies beside it, and the distance comes out too
    large by about (offset)^2 / (2 distance) -- up to 0.4 voxel one or two voxels off the surface of a
    sphere. Every candidate is a point on the surface, so a round can only bring the distance closer
    to the true one (`np.roll` wraps around at the faces of the grid; a candidate from the far side is
    still a surface point and is only taken if it is nearer)."""
    shape = which.shape
    axes = [np.arange(s, dtype=np.float64).reshape([-1 if a == b else 1 for b in range(3)]) for a, s in enumerate(shape)]

    def squared(owner):
        return sum((axes[a] - closest_index[a][owner]) ** 2 for a in range(3))

    best = squared(which)
    used = 0
    for _ in range(passes):
        used += 1
        changed = 0
        for shift in _NEIGHBOURS:
            candidate = np.roll(which, shift, axis=(0, 1, 2))
            d2 = squared(candidate)
            better = d2 < best - 1e-12
            if better.any():
                changed += int(better.sum())
                which = np.where(better, candidate, which)
                best = np.where(better, d2, best)
        if not changed:
            break
    return which, np.sqrt(best), used


@dataclass
class SignedDistance:
    """Signed distance (nm, positive inside the selected features) on the voxel grid.

    `values` holds it at the voxel centres; `at` interpolates it trilinearly to points (NaN outside
    the grid). `cut` marks the voxels whose nearest surface voxel lies next to an invalid voxel, i.e.
    whose nearest surface point is probably on the cut-off edge of the surface (`cut_at`, nearest
    voxel; all False for `"binary"`). `band` holds the flat indices of the voxels at the surface: the
    valid corners of every cube holding a grid edge that the selected surface crosses between two
    valid voxels. An invalid voxel takes the sign of most of its valid neighbours (`fill_invalid`);
    `valid` is the valid region (`valid_at`). `passes`: refinement passes used."""

    grid: Grid
    values: np.ndarray
    cut: np.ndarray
    band: np.ndarray = dataclass_field(default_factory=lambda: np.zeros(0, np.int64))
    valid: np.ndarray | None = None
    passes: int = 0

    @classmethod
    def build(
        cls,
        field: np.ndarray,
        valid: np.ndarray,
        level: float,
        grid: Grid,
        labels: np.ndarray,
        selected,
        side: str = "above",
        method: str = "gradient",
        mesh: Mesh | None = None,
        newton_steps: int = 3,
        refine_passes: int = 2,
    ) -> SignedDistance:
        h = grid.bin_size
        inside = np.isin(labels, list(selected))
        same_side = side_mask(field, valid, level, side)
        opposite = valid & ~same_side
        # The sign of an invalid voxel is that of most of its valid neighbours (`fill_invalid`): no
        # surface runs between a feature and the invalid region, so the sign must not change there
        # either (else the trilinear interpolation makes a zero crossing out of nothing at every edge
        # of a feature).
        inside_sign = fill_invalid(inside.astype(np.float64), valid) > 0.5
        if method == "binary":
            d_in = distance_transform_edt(~opposite)
            d_out = distance_transform_edt(~inside)
            values = np.where(inside_sign, d_in - 0.5, -(d_out - 0.5)) * h
            return cls(grid, values, np.zeros(field.shape, bool), valid=valid)

        # The voxels at the surface: the valid corners of every cube that holds a grid edge between a
        # voxel of the selected features and a valid voxel on the other side (an edge the surface
        # crosses). A cube with an invalid corner counts too, as long as it holds such an edge.
        n = field.shape
        surface_cube = np.zeros(tuple(m - 1 for m in n), bool)
        for axis in range(3):
            a = tuple(slice(None, -1) if c == axis else slice(None) for c in range(3))
            b = tuple(slice(1, None) if c == axis else slice(None) for c in range(3))
            cross = (inside[a] & opposite[b]) | (opposite[a] & inside[b])
            others = [c for c in range(3) if c != axis]
            for lo0 in (0, 1):
                for lo1 in (0, 1):
                    sl = [slice(None)] * 3
                    sl[others[0]] = slice(lo0, n[others[0]] - 1 + lo0)
                    sl[others[1]] = slice(lo1, n[others[1]] - 1 + lo1)
                    surface_cube |= cross[tuple(sl)]
        band_mask = np.zeros(n, bool)
        for i, j, k in _CUBE_CORNERS:
            band_mask[i : n[0] - 1 + i, j : n[1] - 1 + j, k : n[2] - 1 + k] |= surface_cube
        band_mask &= valid
        band = np.flatnonzero(band_mask)
        if band.size == 0:
            raise ValueError("the selected features have no surface inside the valid region")
        band_index = np.stack(np.unravel_index(band, n)).astype(np.float64)  # (3, nb)

        if method == "mesh":
            if mesh is None:
                mesh = isosurface_mesh(field, valid, level, grid, labels=labels)
            sub = mesh.select(selected)
            _, closest = mesh_distance(grid.to_world(band_index.T), sub.vertices, sub.faces)
            closest_index = grid.to_index(*closest.T)
        elif method == "gradient":
            sign = 1.0 if side == "above" else -1.0
            g = sign * (np.where(valid, field, 0.0) - level)
            g = np.where(same_side & ~inside, -np.abs(g), g)  # other features of this side: outside
            g = fill_invalid(g, valid)
            gradient = np.gradient(g)
            p = band_index.copy()
            upper = (np.array(n) - 1)[:, None]
            for _ in range(newton_steps):
                value = _trilinear(g, p)
                grad = np.stack([_trilinear(gr, p) for gr in gradient])
                norm2 = (grad**2).sum(axis=0)
                step = np.where(norm2 > 0, value / np.where(norm2 > 0, norm2, 1.0), 0.0)
                p = np.clip(p - grad * step, 0, upper)
            # A Newton step can run off where the field is flat; such a point is no surface point.
            # The surface runs through a cube of which the voxel is a corner, so its nearest surface
            # point lies within a cube diagonal; the field must be at the level there; and the point
            # must lie in a cube that holds a crossing between two valid voxels -- else it is on a
            # surface the filling of the invalid voxels made up.
            value = _trilinear(g, p)
            grad = np.sqrt(sum(_trilinear(gr, p) ** 2 for gr in gradient))
            cell = np.clip(np.floor(p).astype(np.int64), 0, (np.array(n) - 2)[:, None])
            good = (
                (np.sqrt(((p - band_index) ** 2).sum(axis=0)) <= np.sqrt(3) + 1e-9)
                & (np.abs(value) <= 0.05 * np.maximum(grad, 1e-300))
                & surface_cube[tuple(cell)]
            )
            # Where the Newton steps fail (seen at a single valid voxel just below the threshold,
            # sticking out of a feature into the invalid region), a voxel at the end of a crossing
            # edge takes the crossing point on that edge (linear, as marching cubes places it).
            edge_point, has_edge = _edge_crossings(g, inside, opposite, band)
            fallback = ~good & has_edge
            p[:, fallback] = edge_point[:, fallback]
            good |= fallback
            if not good.any():
                raise ValueError("no surface point found by the Newton steps")
            band, p = band[good], p[:, good]
            band_mask = np.zeros(field.shape, bool)
            band_mask.flat[band] = True
            closest_index = p
        else:
            raise ValueError(f"unknown method {method!r}")

        nearest = distance_transform_edt(~band_mask, return_distances=False, return_indices=True)
        nearest_flat = np.ravel_multi_index(tuple(nearest), n)
        position_in_band = np.full(np.prod(n), -1, np.int64)
        position_in_band[band] = np.arange(band.size)
        which = position_in_band[nearest_flat].reshape(n)  # every voxel -> its nearest band voxel
        del nearest, nearest_flat
        which, distance, used = _refine_owners(which, closest_index, refine_passes)
        distance *= h
        values = np.where(inside_sign, distance, -distance)
        cut_band = edge_mask(valid).ravel()[band]
        return cls(grid, values, cut_band[which], band, valid, used)

    def at(self, x, y, z) -> np.ndarray:
        index = self.grid.to_index(x, y, z)
        upper = (np.array(self.grid.shape) - 0.5)[:, None]
        outside = ((index < -0.5) | (index > upper)).any(axis=0)
        d = _trilinear(self.values, index)
        d[outside] = np.nan
        return d

    def _voxel(self, x, y, z):
        index = np.rint(self.grid.to_index(x, y, z)).astype(np.int64)
        return tuple(np.clip(index, 0, (np.array(self.grid.shape) - 1)[:, None]))

    def cut_at(self, x, y, z) -> np.ndarray:
        return self.cut[self._voxel(x, y, z)]

    def valid_at(self, x, y, z) -> np.ndarray:
        """Whether the voxel of each point is valid (a point outside the grid takes the nearest)."""
        return self.valid[self._voxel(x, y, z)]


# -- pipeline and proxigram -----------------------------------------------------------------------


@dataclass
class PipelineResult:
    grid: Grid
    counts: MultiplicityCounts
    field: np.ndarray
    valid: np.ndarray
    level: float
    side: str
    labels: np.ndarray
    features: list[Feature]

    def signed_distance(self, selected, method: str = "gradient", mesh: Mesh | None = None) -> SignedDistance:
        return SignedDistance.build(
            self.field, self.valid, self.level, self.grid, self.labels, selected, self.side, method, mesh
        )

    def mesh(self) -> Mesh:
        return isosurface_mesh(self.field, self.valid, self.level, self.grid, labels=self.labels)


def run_pipeline(
    x, y, z, mult, event, *, bin_size: float, min_counts: int, sigma: float | None, level: float,
    side: str = "above", min_voxels: int = 1, roi=None, counts: MultiplicityCounts | None = None,
    margin: float = 0.0,
) -> PipelineResult:  # fmt: skip
    """Counts -> PME field (as the interface view builds it) -> valid region -> features.

    `margin` (nm): voxels this close to the exterior are made invalid before the smoothing
    (`valid_region`), so their PME enters nothing."""
    if counts is None:
        counts = multiplicity_counts(x, y, z, mult, bin_size, roi=roi)
    volume = multiplicity_volume_from_counts(counts, min_counts)
    field = volume.pme_volume
    if margin > 0:
        field = np.where(valid_region(counts.count_volume, min_counts, bin_size, margin), field, np.nan)
    if sigma:
        field = smooth_volume(field, sigma, bin_size)
    valid = np.isfinite(field)
    grid = Grid((counts.x_edges, counts.y_edges, counts.z_edges))
    labels, features = find_features(field, valid, level, grid, counts.count_volume, side, min_voxels)
    return PipelineResult(grid, counts, field, valid, level, side, labels, features)


def proxigram(
    result: PipelineResult,
    selected,
    x, y, z, mult, event,
    edges: np.ndarray,
    *,
    method: str = "gradient",
    exclude_cut: bool = False,
    only_valid: bool = True,
    distance: SignedDistance | None = None,
    numerator: np.ndarray | None = None,
    counted: np.ndarray | None = None,
    n_threads: int | None = None,
) -> MultiplicityProxigram:  # fmt: skip
    """PME (or, with `numerator`/`counted`, any per-ion fraction, e.g. a concentration among the
    ranged ions) over the signed distance to the surface of the `selected` features, on `edges`.

    The ions in valid voxels take part (`only_valid`; False: every ion inside the grid, as in the
    plane mode every ion does), and with `exclude_cut` not those whose nearest surface point is
    probably on the cut-off edge of the surface (`SignedDistance.cut_at`). Counts and error over events as the plane mode's proxigram
    (`proxigram_one_pass`)."""
    x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
    event = np.asarray(event)
    if distance is None:
        distance = result.signed_distance(selected, method)
    if numerator is None:
        numerator = np.asarray(mult) > 1

    def block_values(start, stop):
        d = distance.at(x[start:stop], y[start:stop], z[start:stop])
        keep = np.isfinite(d)
        if exclude_cut:
            keep &= ~distance.cut_at(x[start:stop], y[start:stop], z[start:stop])
        if only_valid:
            keep &= distance.valid_at(x[start:stop], y[start:stop], z[start:stop])
        if counted is not None:
            keep &= counted[start:stop]
        return d[keep], numerator[start:stop][keep], event[start:stop][keep]

    blocks = proxigram_blocks(event, x.size)
    n_ions, n_selected, err = proxigram_one_pass(blocks, block_values, np.asarray(edges, dtype=np.float64), n_threads=n_threads)
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = n_selected / n_ions
    return MultiplicityProxigram(edges=np.asarray(edges, dtype=np.float64), fraction=fraction, n_ions=n_ions, fraction_err=err)
