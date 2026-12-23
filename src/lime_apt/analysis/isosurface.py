"""Isosurface mode of the interface analysis (issue #109): connected features of a scalar field above
or below a threshold, the signed distance of every ion to their surface, and the proxigram across it.

The plane mode (`lime_apt.analysis.interface`) fits one plane through the crossings of the field at
the threshold. Where the field shows features without one flat boundary -- clusters, diffuse
regions, several inclined boundaries -- this module keeps the surface itself:

1. **Field and valid region** (`isosurface_field`, `valid_region`): the field from the voxel counts
   exactly as the plane mode builds it (the ratio of two counts, NaN below the minimum occupancy,
   optionally smoothed by `smooth_volume`), with the voxels within `margin` of the specimen's
   surface made invalid before the smoothing. Invalid voxels are on neither side of the threshold:
   they belong to no feature, and a crossing counts only between two valid voxels.
2. **Features** (`find_features`): connected regions of valid voxels at or above (`side="above"`)
   or below the threshold, with 26-connectivity -- so that all same-side corners of a marching cube
   belong to one feature and every triangle of the surface has exactly one. A feature next to an
   invalid voxel or a face of the grid `touches_edge`: its surface is cut off there.
3. **Surface** (`surface_mesh`): the rule applied to the output of marching cubes (computed by the
   GUI with `pyqtgraph.functions.isosurface` on `fill_invalid(field, valid)`; this module has no
   pyqtgraph): a triangle is kept if a vertex of it lies on a grid edge between two valid voxels, and
   carries the label of its feature.
4. **Signed distance** (`SignedDistance`): positive inside the selected features, on the voxel grid,
   interpolated trilinearly to the ions. Needs no mesh: nearest surface points of the voxels at the
   surface by Newton steps on the trilinear field (with the crossing on the voxel's own edge where
   they fail), carried to every voxel by the feature transform of `distance_transform_edt`, refined
   twice over the 26 neighbors.
5. **Proxigram** (`multiplicity_feature_proxigram`, `concentration_feature_proxigram`): the ions in
   valid voxels binned by that distance, with the counts and the error over events of the plane
   mode's proxigram (`proxigram_one_pass`).

Taken over unchanged from the prototype of step 1 (`studies/issue109_isosurface/isosurface.py`,
method "gradient"); `tests/test_issue109_isosurface.py` checks the two give the same numbers bit for
bit. docs/user_guide.md#interface-isosurface-mode has the reasoning and the accuracy.

Observed multiplicity is the binomially thinned true one: a PME field, and so the features found in
it, depends on the detection efficiency of the instrument (CONTRIBUTING.md, "Code conventions").
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

# scipy.ndimage's __init__.py imports connected-component labeling (`_ni_label`), whose DLL the
# application control policy on the Windows development machine has blocked before; the functions below do not need it. Try the public import first (it works on every
# other machine), fall back to the private submodules only if it fails. `label` itself needs
# `_ni_label`: it is imported where it is used (`_label`), so that a block stops the isosurface
# mode only, not the import of this module (and with it the interface view).
try:
    from scipy.ndimage import (
        binary_dilation,
        distance_transform_edt,
        map_coordinates,
        uniform_filter,
    )
except ImportError:
    from scipy.ndimage._filters import uniform_filter
    from scipy.ndimage._interpolation import map_coordinates
    from scipy.ndimage._morphology import binary_dilation, distance_transform_edt

from lime_apt.analysis.event_ratio import _groups, histogram_bin_index, ratios_in_blocks
from lime_apt.analysis.interface import (
    PROXIGRAM_BYTES_PER_ION,
    PROXIGRAM_GROUP_BYTES,
    ConcentrationProxigram,
    proxigram_blocks,
    smooth_volume,
)
from lime_apt.analysis.multiplicity import MultiplicityProxigram
from lime_apt.core.pairs import Cancelled

SIDES = ("above", "below")
_CUBE_CORNERS = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]


def _label(mask: np.ndarray, structure=None):
    try:
        from scipy.ndimage import label
    except ImportError:
        from scipy.ndimage._measurements import label
    return label(mask, structure=structure)


def _check(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled()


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


# -- field and valid region -------------------------------------------------------------------------


def valid_region(count_volume: np.ndarray, min_counts: int, bin_size: float, margin: float = 0.0) -> np.ndarray:
    """Voxels whose field value counts: at least `min_counts` ions, and more than `margin` nm (voxel
    centre to voxel centre) from the exterior.

    The exterior is the region below `min_counts` connected to a face of the grid -- outside the
    specimen. Any other region below `min_counts` is a hole inside the specimen: invalid, but no
    margin is kept around it. The margin leaves out the shell under the specimen's surface, whose
    PME can differ from the inside: without it an isosurface can wrap the specimen
    (docs/user_guide.md#interface-isosurface-mode)."""
    low = np.asarray(count_volume) < min_counts
    if margin <= 0:
        return ~low
    labels, _ = _label(low)
    faces = [labels[0], labels[-1], labels[:, 0], labels[:, -1], labels[:, :, 0], labels[:, :, -1]]
    border = np.unique(np.concatenate([f.ravel() for f in faces]))
    exterior = np.isin(labels, border[border > 0])
    if not exterior.any():  # the specimen fills the grid: the outside of the grid is the exterior
        exterior = np.pad(np.zeros(low.shape, bool), 1, constant_values=True)
        depth = distance_transform_edt(~exterior)[1:-1, 1:-1, 1:-1]
    else:
        depth = distance_transform_edt(~exterior)
    return ~low & (depth * bin_size > margin + 1e-9)


def isosurface_field(
    numerator_volume: np.ndarray,
    count_volume: np.ndarray,
    min_counts: int,
    bin_size: float,
    sigma: float | None = None,
    margin: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """`(field, valid)`: the ratio `numerator_volume / count_volume` (local PME: the ions of multiple
    events over all ions; concentration: the target species' ions over the ranged ions), NaN below
    `min_counts`, as `multiplicity_volume_from_counts`/`concentration_volume_from_counts` give it;
    then NaN within `margin` nm of the exterior (`valid_region`); then, with `sigma` (nm), smoothed
    by `smooth_volume`. `valid` is where the field is finite. Without a margin the field is the
    plane mode's bit for bit."""
    with np.errstate(divide="ignore", invalid="ignore"):
        field = np.where(count_volume >= min_counts, numerator_volume / count_volume, np.nan)
    if margin > 0:
        field = np.where(valid_region(count_volume, min_counts, bin_size, margin), field, np.nan)
    if sigma:
        field = smooth_volume(field, sigma, bin_size)
    return field, np.isfinite(field)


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


def fill_invalid(field: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """`field` with every invalid voxel set to the mean of its valid 26-neighbors, or, where it has
    none, to the value of its nearest valid voxel.

    The mean first, because next to a single invalid voxel several valid voxels are equally near and
    the nearest one is an arbitrary choice: taking the one from the other side of a surface turned
    the sign of the voxel over the surface."""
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


# -- features -------------------------------------------------------------------------------------


@dataclass
class IsoFeature:
    """One connected region of valid voxels on one side of the threshold.

    `label` its number in the label volume (1 the largest), `n_voxels` and `volume_nm3` its size,
    `n_ions` the ion count of its voxels (the counts the field was built from: all ions for local
    PME, the ranged ions for a concentration), `centroid` their ion-weighted centre (nm),
    `edge_voxels` how many of its voxels lie next to an invalid voxel or on a face of the grid
    (26-neighbourhood), `touches_edge` whether there is any -- its surface is cut off there. `bbox`
    is `(lowest, highest)` voxel centre (nm). `mean_inside` is the field of the feature as a whole:
    the sum of the numerator counts over the sum of the counts of its voxels (NaN without a
    `numerator_volume`)."""

    label: int
    side: str
    n_voxels: int
    volume_nm3: float
    n_ions: int
    centroid: np.ndarray
    edge_voxels: int
    touches_edge: bool
    bbox: tuple[np.ndarray, np.ndarray]
    mean_inside: float


def find_features(
    field: np.ndarray,
    valid: np.ndarray,
    level: float,
    grid: Grid,
    count_volume: np.ndarray,
    side: str = "above",
    min_voxels: int = 1,
    connectivity: int = 26,
    *,
    numerator_volume: np.ndarray | None = None,
    cancel=None,
) -> tuple[np.ndarray, list[IsoFeature]]:
    """Label the connected regions on `side` of `level` and describe them.

    Returns `labels` (int32, 0 outside every feature, features numbered 1..n by size, largest first)
    and the `IsoFeature`s in that order. Regions of fewer than `min_voxels` voxels are dropped (label
    0). `connectivity` 26 (default: corners count) or 6 (faces only)."""
    region = side_mask(field, valid, level, side)
    structure = np.ones((3, 3, 3), bool) if connectivity == 26 else None
    raw, n = _label(region, structure=structure)
    _check(cancel)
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
    if numerator_volume is not None:
        numerator = np.bincount(flat, weights=np.asarray(numerator_volume, dtype=np.float64).ravel(), minlength=m + 1)
    centres = [grid.centres(a) for a in range(3)]
    index = np.indices(field.shape)
    edge_count = np.bincount(flat[edge_mask(valid).ravel()], minlength=m + 1)
    weighted = [np.bincount(flat, weights=counts * centres[a][index[a].ravel()], minlength=m + 1) for a in range(3)]
    plain = [np.bincount(flat, weights=centres[a][index[a].ravel()], minlength=m + 1) for a in range(3)]
    _check(cancel)
    # the extremes of each feature's voxel indices, in one pass over the voxels
    lowest = [np.full(m + 1, np.iinfo(np.int64).max) for _ in range(3)]
    highest = [np.full(m + 1, -1) for _ in range(3)]
    for a in range(3):
        np.minimum.at(lowest[a], flat, index[a].ravel())
        np.maximum.at(highest[a], flat, index[a].ravel())
    voxel_volume = grid.bin_size**3
    features = []
    for k in range(1, m + 1):
        if n_ions[k] > 0:
            centroid = np.array([w[k] / n_ions[k] for w in weighted])
        else:
            centroid = np.array([p[k] / n_voxels[k] for p in plain])
        lo = np.array([centres[a][lowest[a][k]] for a in range(3)])
        hi = np.array([centres[a][highest[a][k]] for a in range(3)])
        mean_inside = float(numerator[k] / n_ions[k]) if numerator_volume is not None and n_ions[k] > 0 else float("nan")
        feature = IsoFeature(
            k, side, int(n_voxels[k]), float(n_voxels[k] * voxel_volume), int(n_ions[k]), centroid,
            int(edge_count[k]), bool(edge_count[k]), (lo, hi), mean_inside,
        )  # fmt: skip
        features.append(feature)
    return labels, features


# -- selection across computations ----------------------------------------------------------------

# The share of the smaller of two features that has to lie in the other for them to be one feature
# before and after a change of settings. Half: then the smaller one lies mostly inside the larger,
# which is what a growing or shrinking feature (a threshold moved a little) does -- as a share of the
# *old* feature's voxels alone, a feature that shrinks to its core (12 % of its former voxels, all of
# them inside it) would be lost, and one that grows would not. Below half, more of the smaller one
# lies outside the other than in it: moved, or another feature. At most two features can share the
# half of a feature exactly; the one with more overlap, and then the larger one, is taken.
FEATURE_MATCH_MIN_SHARE = 0.5


@dataclass(frozen=True)
class SelectionCarry:
    """What `carry_selection` found: `selected` the numbers of the new features that stand for the
    selected old ones (increasing), `lost` the numbers of the selected old features without a
    counterpart, `method` "overlap" (same grid) or "centroid" (another voxel size or region)."""

    selected: tuple[int, ...]
    lost: tuple[int, ...]
    method: str


def same_grid(a: Grid, b: Grid) -> bool:
    """Whether two grids have the same voxels (the same bin edges, up to rounding)."""
    if a.shape != b.shape:
        return False
    tolerance = 1e-6 * a.bin_size
    return all(np.allclose(ea, eb, rtol=0.0, atol=tolerance) for ea, eb in zip(a.edges, b.edges))


def carry_selection(
    old_labels: np.ndarray,
    old_grid: Grid,
    old_features: list[IsoFeature],
    selected,
    new_labels: np.ndarray,
    new_grid: Grid,
    *,
    min_share: float = FEATURE_MATCH_MIN_SHARE,
) -> SelectionCarry:
    """The features of a new computation (`new_labels`, on `new_grid`) that stand for the features
    `selected` (numbers) of the old one (`old_labels`, `old_grid`, `old_features`).

    * All old features selected (also: there were none): all new features are selected, whatever
      their numbers; nothing is lost.
    * Same grid (`same_grid`): every selected old feature goes to the new feature it overlaps most
      (voxels in both; on a tie the one with the lower number, i.e. the larger), if that overlap is
      at least `min_share` of the smaller of the two features (`FEATURE_MATCH_MIN_SHARE`). A feature
      that splits keeps its larger part, one that merges with another gives its number to the
      merged one, one that shrinks or grows stays.
    * Another grid (voxel size or region changed, voxels no longer correspond): the new feature
      whose voxel contains the old feature's centroid (`IsoFeature.centroid`, nm). A centroid in no
      feature or outside the grid is no counterpart -- a ring-shaped feature's centroid lies outside
      it, so this rule can lose one the overlap rule would keep.
    * A selected feature with no counterpart is in `lost`; a number that is not an old feature's is
      lost as well. Nothing selected stays nothing selected (the user deselected everything).

    Pure: arrays in, numbers out."""
    old_numbers = {f.label: f for f in old_features}
    selected_set = {int(k) for k in selected}
    n_new = int(new_labels.max()) if new_labels.size else 0
    all_new = tuple(range(1, n_new + 1))
    if set(old_numbers) <= selected_set and not (selected_set - set(old_numbers)):
        # all selected (or nothing there to select): all of what there is now
        return SelectionCarry(all_new, (), "overlap" if same_grid(old_grid, new_grid) else "centroid")
    wanted = sorted(selected_set)
    found: set[int] = set()
    lost: list[int] = []
    if same_grid(old_grid, new_grid):
        method = "overlap"
        counterpart = _overlap_counterparts(old_labels, new_labels, [k for k in wanted if k in old_numbers], min_share)
    else:
        method = "centroid"
        counterpart = {k: _centroid_counterpart(old_numbers[k], new_labels, new_grid) for k in wanted if k in old_numbers}
    for k in wanted:
        new = counterpart.get(k, 0)
        if new:
            found.add(new)
        else:
            lost.append(k)
    return SelectionCarry(tuple(sorted(found)), tuple(lost), method)


def _overlap_counterparts(old_labels, new_labels, wanted, min_share) -> dict[int, int]:
    """`{old number: new number}` for the old features in `wanted` that have a counterpart on the
    same grid (see `carry_selection`); one pass over the voxels that belong to a wanted feature."""
    if not wanted:
        return {}
    old = np.asarray(old_labels).ravel()
    new = np.asarray(new_labels).ravel()
    n_new = int(new.max()) if new.size else 0
    in_wanted = np.isin(old, wanted)
    sizes_old = np.bincount(old, minlength=int(old.max()) + 1)
    sizes_new = np.bincount(new, minlength=n_new + 1)
    both = in_wanted & (new > 0)
    key = old[both].astype(np.int64) * (n_new + 1) + new[both]
    pairs, counts = np.unique(key, return_counts=True)
    result: dict[int, int] = {}
    best_overlap: dict[int, int] = {}
    for pair, count in zip(pairs.tolist(), counts.tolist()):  # increasing: lower new number first
        k, n = divmod(pair, n_new + 1)
        if count > best_overlap.get(k, 0):
            best_overlap[k], result[k] = count, n
    for k in list(result):
        smaller = min(int(sizes_old[k]), int(sizes_new[result[k]]))
        if best_overlap[k] < min_share * smaller - 1e-9:
            del result[k]
    return result


def _centroid_counterpart(feature: IsoFeature, new_labels, new_grid: Grid) -> int:
    """The number of the new feature whose voxel contains `feature`'s centroid, 0 if none does."""
    index = []
    for coordinate, edges, n in zip(feature.centroid, new_grid.edges, new_labels.shape):
        position = (float(coordinate) - float(edges[0])) / new_grid.bin_size
        if not 0.0 <= position <= n:  # the upper edge of the grid belongs to the last voxel
            return 0
        index.append(min(int(np.floor(position)), n - 1))
    return int(new_labels[tuple(index)])


# -- surface --------------------------------------------------------------------------------------


@dataclass
class IsoMesh:
    """Triangles of the isosurface: `vertices` (nm, `(nv, 3)`), `faces` (`(nf, 3)` vertex indices),
    `face_label` the feature of each triangle (0: none, e.g. a feature below the minimum size)."""

    vertices: np.ndarray
    faces: np.ndarray
    face_label: np.ndarray

    def select(self, labels) -> IsoMesh:
        """The triangles of the features `labels` only, with the vertices they use."""
        keep = np.isin(self.face_label, list(labels))
        used, faces = np.unique(self.faces[keep], return_inverse=True)
        return IsoMesh(self.vertices[used], faces.reshape(-1, 3), self.face_label[keep])


def _cube_max(values: np.ndarray) -> np.ndarray:
    n = values.shape
    out = np.zeros(tuple(s - 1 for s in n), values.dtype)
    for i, j, k in _CUBE_CORNERS:
        np.maximum(out, values[i : n[0] - 1 + i, j : n[1] - 1 + j, k : n[2] - 1 + k], out=out)
    return out


def surface_mesh(
    vertices: np.ndarray, faces: np.ndarray, valid: np.ndarray, grid: Grid, labels: np.ndarray | None = None
) -> IsoMesh:
    """The isosurface from the output of marching cubes on `fill_invalid(field, valid)` -- `vertices`
    in index coordinates (vertex `i` of the grid at index `i`), `faces` their indices -- without the
    surface the invalid voxels make up.

    Every vertex lies on a grid edge between two voxel centres. A triangle is kept if at least one of
    its vertices lies on an edge between two valid voxels -- a crossing that the data show; its other
    vertices may come from the filling, but reach at most one cube into the invalid region. Every
    crossing between two valid voxels is thus covered, the same set of crossings `SignedDistance`
    uses. (Dropping every cube with an invalid corner also drops crossings between two valid voxels
    and leaves a sign change without a surface next to every invalid voxel; dropping every triangle
    with one filled vertex leaves gaps there too.) Each triangle's cube is the one around its
    centroid; with `labels` (from `find_features`, 26-connectivity), `face_label` is the feature of
    the cube's same-side corners."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    if faces.shape[0] == 0:
        return IsoMesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.int32))
    upper = np.array(valid.shape) - 1
    lo = np.floor(vertices + 1e-9).astype(np.int64)
    hi = lo + (vertices - lo > 1e-9)
    lo, hi = np.clip(lo, 0, upper), np.clip(hi, 0, upper)
    vertex_ok = valid[tuple(lo.T)] & valid[tuple(hi.T)]
    keep = vertex_ok[faces].any(axis=1)
    faces = faces[keep]
    cube = np.clip(np.floor(vertices[faces].mean(axis=1)).astype(np.int64), 0, upper - 1)
    face_label = (_cube_max(labels)[tuple(cube.T)] if labels is not None else np.zeros(faces.shape[0])).astype(np.int32)
    used, faces = np.unique(faces, return_inverse=True)
    return IsoMesh(grid.to_world(vertices[used]), faces.reshape(-1, 3).astype(np.int64), face_label)


@dataclass
class DirectionArrows:
    """Where to draw direction arrows on the surface of the features and which way they point.

    `labels` `(n,)` the feature of each arrow, `positions` `(n, 3)` (nm, on the surface) and
    `directions` `(n, 3)` unit vectors towards the positive side of the proxigram (the inside)."""

    labels: np.ndarray
    positions: np.ndarray
    directions: np.ndarray


def _farthest_points(points: np.ndarray, n: int) -> np.ndarray:
    """Indices of `n` points spread over `points` by farthest-point sampling, deterministic: it starts
    at the lowest x (lowest index among ties) and keeps adding the point farthest from those taken."""
    n = min(n, points.shape[0])
    chosen = [int(np.argmin(points[:, 0]))]
    nearest = np.linalg.norm(points - points[chosen[0]], axis=1)
    while len(chosen) < n:
        k = int(np.argmax(nearest))
        chosen.append(k)
        nearest = np.minimum(nearest, np.linalg.norm(points - points[k], axis=1))
    return np.asarray(chosen)


def direction_arrows(
    mesh: IsoMesh, filled: np.ndarray, grid: Grid, side: str, features: list[IsoFeature], per_feature: int = 4
) -> DirectionArrows:
    """Up to `per_feature` arrows on the surface of each of `features`, pointing inside (the positive
    side of the proxigram: the side of `side`, "above" or "below" the threshold).

    The arrows sit on triangles spread evenly over a feature's surface (`_farthest_points` on the
    triangle centres). Each points along the triangle's normal, turned to the side the field
    says is inside: towards a higher field for "above", a lower one for "below" (the field `filled`,
    as `fill_invalid` gives it, read one voxel either side of the centre). The winding of the
    triangles plays no part. Where the field is flat there, the direction is the one towards the
    feature's centroid. Pure geometry on the mesh: nothing is computed that the surface does not
    show."""
    sign = 1.0 if side == "above" else -1.0
    labels, positions, directions = [], [], []
    corners = mesh.vertices[mesh.faces]  # (nf, 3, 3)
    centres = corners.mean(axis=1)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(normals, axis=1)
    for feature in features:
        faces = np.flatnonzero((mesh.face_label == feature.label) & (length > 1e-12))
        if faces.size == 0:
            continue
        pick = faces[_farthest_points(centres[faces], per_feature)]
        point = centres[pick]
        unit = normals[pick] / length[pick, None]
        index = grid.to_index(point[:, 0], point[:, 1], point[:, 2])  # (3, n)
        gradient = np.empty((point.shape[0], 3))
        for axis in range(3):
            step = np.zeros((3, 1))
            step[axis] = 1.0
            gradient[:, axis] = (_trilinear(filled, index + step) - _trilinear(filled, index - step)) / 2.0
        inward = sign * gradient
        flat = np.linalg.norm(inward, axis=1) < 1e-12
        inward[flat] = np.asarray(feature.centroid)[None, :] - point[flat]
        unit = np.where(((unit * inward).sum(axis=1) < 0)[:, None], -unit, unit)
        labels.append(np.full(pick.size, feature.label, dtype=np.int32))
        positions.append(point)
        directions.append(unit)
    if not labels:
        return DirectionArrows(np.zeros(0, np.int32), np.zeros((0, 3)), np.zeros((0, 3)))
    return DirectionArrows(np.concatenate(labels), np.vstack(positions), np.vstack(directions))


# -- signed distance on the grid ------------------------------------------------------------------


def _trilinear(volume: np.ndarray, index: np.ndarray) -> np.ndarray:
    return map_coordinates(volume, index, order=1, mode="nearest")


def _edge_crossings(g: np.ndarray, inside: np.ndarray, opposite: np.ndarray, band: np.ndarray):
    """For each voxel of `band` (flat indices), the nearest point where `g` crosses 0 on a grid edge
    from it to a 6-neighbor on the other side (`inside` against `opposite`), linear between the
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


def _refine_owners(which: np.ndarray, closest_index: np.ndarray, passes: int, cancel=None) -> tuple[np.ndarray, np.ndarray, int]:
    """Distance (in voxels) of every voxel centre to the surface point of its owner `which` (a band
    voxel), after up to `passes` rounds in which each voxel takes over the owner of a 26-neighbor
    whose surface point is nearer to it.

    The feature transform gives every voxel its nearest *band voxel*; that voxel's surface point is
    not the nearest surface point of the voxel, but lies beside it, and the distance comes out too
    large by about (offset)^2 / (2 distance) -- up to 0.4 voxel one or two voxels off the surface of a
    sphere. Every candidate is a point on the surface, so a round can only bring the distance closer
    to the true one (`np.roll` wraps around at the faces of the grid; a candidate from the far side is
    still a surface point and is only taken if it is nearer). Two rounds reach what more give (step 1
    of issue #109, `studies/issue109_isosurface/07_refine_passes.py`)."""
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
            _check(cancel)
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
    voxel). `band` holds the flat indices of the voxels at the surface: the valid corners of every
    cube holding a grid edge that the selected surface crosses between two valid voxels. An invalid
    voxel takes the sign of most of its valid neighbors (`fill_invalid`); `valid` is the valid
    region (`valid_at`). `passes`: refinement passes used."""

    grid: Grid
    values: np.ndarray
    cut: np.ndarray
    band: np.ndarray
    valid: np.ndarray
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
        *,
        newton_steps: int = 3,
        refine_passes: int = 2,
        cancel=None,
    ) -> SignedDistance:
        """The distance to the surface of the features `selected` (labels of `labels`), to the nearest
        of them where there are several. `cancel` is checked between the steps (`Cancelled`)."""
        _check(cancel)
        h = grid.bin_size
        inside = np.isin(labels, list(selected))
        same_side = side_mask(field, valid, level, side)
        opposite = valid & ~same_side
        # The sign of an invalid voxel is that of most of its valid neighbors (`fill_invalid`): no
        # surface runs between a feature and the invalid region, so the sign must not change there
        # either (else the trilinear interpolation makes a zero crossing out of nothing at every edge
        # of a feature).
        inside_sign = fill_invalid(inside.astype(np.float64), valid) > 0.5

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
        _check(cancel)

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
        _check(cancel)

        nearest = distance_transform_edt(~band_mask, return_distances=False, return_indices=True)
        nearest_flat = np.ravel_multi_index(tuple(nearest), n)
        position_in_band = np.full(np.prod(n), -1, np.int64)
        position_in_band[band] = np.arange(band.size)
        which = position_in_band[nearest_flat].reshape(n)  # every voxel -> its nearest band voxel
        del nearest, nearest_flat
        which, distance, used = _refine_owners(which, closest_index, refine_passes, cancel)
        distance *= h
        values = np.where(inside_sign, distance, -distance)
        cut_band = edge_mask(valid).ravel()[band]
        return cls(grid, values, cut_band[which], band, valid, used)

    def at(self, x, y, z) -> np.ndarray:
        return self.at_index(self.grid.to_index(x, y, z))

    def at_index(self, index: np.ndarray) -> np.ndarray:
        """`at` for points given as `grid.to_index(x, y, z)`: signed distances that share their
        index (curves on one grid) get it computed once."""
        upper = (np.array(self.grid.shape) - 0.5)[:, None]
        outside = ((index < -0.5) | (index > upper)).any(axis=0)
        d = _trilinear(self.values, index)
        d[outside] = np.nan
        return d

    def voxel_of_index(self, index: np.ndarray):
        """The voxel (index tuple for `cut`, `valid`) of points given as `grid.to_index(x, y, z)`."""
        index = np.rint(index).astype(np.int64)
        return tuple(np.clip(index, 0, (np.array(self.grid.shape) - 1)[:, None]))

    def _voxel(self, x, y, z):
        return self.voxel_of_index(self.grid.to_index(x, y, z))

    def cut_at(self, x, y, z) -> np.ndarray:
        """Whether the nearest surface point of each point is probably on a cut-off edge."""
        return self.cut[self._voxel(x, y, z)]

    def valid_at(self, x, y, z) -> np.ndarray:
        """Whether the voxel of each point is valid (a point outside the grid takes the nearest)."""
        return self.valid[self._voxel(x, y, z)]


# -- proxigram ------------------------------------------------------------------------------------


def valid_ion_mask(grid: Grid, valid: np.ndarray) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """A function `(x, y, z) -> bool array`: whether each ion lies in a valid voxel of `grid`
    (`valid_region`, `isosurface_field`) -- the ions a proxigram takes into account when the voxels
    near the specimen's surface are left out (issue #111; the isosurface mode's own proxigram takes
    the same ions, `SignedDistance.valid_at`).

    The voxel of an ion is the one the voxel counts put it in: `[edge_i, edge_i+1)`, the upper edge of
    the grid belonging to the last voxel. An ion outside the grid is kept (True): nothing is known
    about the voxel it would be in, e.g. outside a region the field was restricted to."""
    valid = np.asarray(valid, dtype=bool)
    shape = valid.shape
    edges = [np.asarray(e, dtype=np.float64) for e in grid.edges]
    h = grid.bin_size

    def mask(x, y, z) -> np.ndarray:
        index = []
        inside = None
        for v, e, n in zip((x, y, z), edges, shape):
            t = (np.asarray(v, dtype=np.float64) - e[0]) / h
            ok = (t >= 0) & (t <= n)
            inside = ok if inside is None else inside & ok
            index.append(np.clip(np.floor(t), 0, n - 1).astype(np.int64))
        return ~inside | valid[tuple(index)]

    return mask



def proxigram_bytes_per_ion(n_curves: int) -> int:
    """The memory of one thread per ion of its block when `n_curves` proxigrams are made in one pass
    (`_feature_proxigrams`): `PROXIGRAM_BYTES_PER_ION` for one curve -- its distances, bin indices
    and (bin, event) groups, measured on a dataset of 122 million ions at 0.1 GiB per thread for a block of 4 million
    ions -- plus `PROXIGRAM_GROUP_BYTES` for the groups of every further curve, which a block holds
    until the blocks' groups are added up in block order (a curve's other arrays are freed before
    the next curve's are made). One curve is the estimate of `proxigram_one_pass` unchanged; each
    extra curve costs 24 bytes per ion of a block per thread, at most 0.1 GiB for a block of 4 million
    ions, and the groups `ratios_in_blocks` keeps for the second pass (up to 24 bytes per ion and
    curve) only as far as the free memory allows. The signed distances are built before the pass
    and held during it: 8 bytes per voxel of the grid (`values`) plus 1 (`cut`) and 8 per voxel at
    the surface (`band`) for each; they are out of the free memory the pass sees."""
    return PROXIGRAM_BYTES_PER_ION + max(n_curves - 1, 0) * PROXIGRAM_GROUP_BYTES


class _BlockDistances:
    """Per block of ions, every signed distance of `distances` and which ions it takes into account:
    those in valid voxels inside the grid, without those at a cut edge with `exclude_cut`. What the
    distances share is done once per block: the ions' voxel index on the grid (when they share a
    grid) and -- when they share a valid region -- which ions lie in a valid voxel."""

    def __init__(self, distances, exclude_cut: bool) -> None:
        self.distances = list(distances)
        self.exclude_cut = exclude_cut
        self.first = self.distances[0]
        self.one_grid = all(d.grid is self.first.grid for d in self.distances)
        self.one_valid = self.one_grid and all(d.valid is self.first.valid for d in self.distances)

    def __call__(self, bx, by, bz) -> list[tuple[np.ndarray, np.ndarray]]:
        """`[(d, keep), ...]`, one per distance, for the ions at `bx, by, bz`."""
        first = self.first
        index = first.grid.to_index(bx, by, bz) if self.one_grid else None
        voxel = first.voxel_of_index(index) if self.one_grid else None
        valid = first.valid[voxel] if self.one_valid else None
        out = []
        for distance in self.distances:
            d = distance.at_index(index) if self.one_grid else distance.at(bx, by, bz)
            keep = np.isfinite(d)
            if self.exclude_cut:
                keep &= ~(distance.cut[voxel] if self.one_grid else distance.cut_at(bx, by, bz))
            keep &= valid if self.one_valid else distance.valid_at(bx, by, bz)
            out.append((d, keep))
        return out


def _feature_proxigrams(distances, x, y, z, event, edges, numerator_of, counted_of, exclude_cut, cancel, n_threads):
    """`[(n_ions, n_numerator, ratio_err), ...]`, one per signed distance in `distances`, in **one**
    pass over the ions: per block of whole events, the ions in valid voxels inside the grid (and not
    at a cut edge with `exclude_cut`) for which `counted_of(start, stop)` holds (None: every ion),
    with `numerator_of(start, stop)`, binned by each distance in turn.

    What the curves share is done once per block (`_BlockDistances`): reading the ions, their voxel
    index on the grid (when the distances share a grid), the numerator, the ions that count, and --
    when they share a valid region -- which ions lie in a valid voxel. Each curve is then exactly
    what a pass of its own gives (`proxigram_one_pass`): the same groups per block, added up in block
    order (`event_ratio.ratios_in_blocks`), so bit for bit."""
    x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
    event = np.asarray(event)
    edges = np.asarray(edges, dtype=np.float64)
    n_bins = edges.size - 1
    in_block = _BlockDistances(distances, exclude_cut)

    def block_groups(start, stop, with_histograms):
        numerator = numerator_of(start, stop)
        counted = None if counted_of is None else counted_of(start, stop)
        block_event = event[start:stop]
        groups, histograms = [], []
        for d, keep in in_block(x[start:stop], y[start:stop], z[start:stop]):
            if counted is not None:
                keep &= counted
            values, selected, ions_event = d[keep], numerator[keep], block_event[keep]
            groups.append(_groups(np.asarray(ions_event), selected, None, histogram_bin_index(values, edges), n_bins))
            if with_histograms:
                histograms.append((np.histogram(values, bins=edges)[0], np.histogram(values[selected], bins=edges)[0]))
        return groups, histograms

    blocks = proxigram_blocks(event, x.size)
    ratios, extras = ratios_in_blocks(
        blocks, block_groups, [n_bins] * len(distances), bytes_per_ion=proxigram_bytes_per_ion(len(distances)),
        n_threads=n_threads, cancel=cancel, purpose="proxigram",
    )  # fmt: skip
    curves = []
    for k, ratio in enumerate(ratios):
        n_all = n_numerator = None
        for histograms in extras:  # in block order, as `proxigram_one_pass` adds them
            h_all, h_numerator = histograms[k]
            n_all = h_all if n_all is None else n_all + h_all
            n_numerator = h_numerator if n_numerator is None else n_numerator + h_numerator
        if n_all is None:
            n_all = n_numerator = np.histogram(np.zeros(0), bins=edges)[0]
        curves.append((n_all, n_numerator, ratio.ratio_err))
    return curves


def feature_quantity_proxigrams(
    distances, x, y, z, mult, species_index, quantities, edges, *, event, decomposition=None,
    exclude_cut: bool = False, cancel=None, n_threads=None,
) -> list[list]:  # fmt: skip
    """The proxigram of every quantity (`lime_apt.analysis.proxigram_quantities.Quantity`: the local
    PME, ion concentrations, element compositions; issue #148) over every signed distance in
    `distances`, in one pass over the ions: `result[k][j]` is quantity `j` over distance `k`. The ions
    as for `multiplicity_feature_proxigrams`; for PME and an ion each curve is bit for bit what
    `multiplicity_feature_proxigrams`/`concentration_feature_proxigrams` give. `mult`,
    `species_index` and `decomposition` as for `proxigram_quantities.quantity_proxigrams`. Memory per
    extra curve: `proxigram_bytes_per_ion`."""
    from lime_apt.analysis.proxigram_quantities import check_inputs, curve_builder

    quantities = list(quantities)
    distances = list(distances)
    check_inputs(quantities, species_index, decomposition)
    if not quantities or not distances:
        return [[] for _ in distances]
    x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
    event = np.asarray(event)
    edges = np.asarray(edges, dtype=np.float64)
    curves = curve_builder(quantities, mult, species_index, decomposition, edges)
    in_block = _BlockDistances(distances, exclude_cut)

    def block_curves(start, stop, first):
        block_event = event[start:stop]
        groups, histograms = [], []
        for d, keep in in_block(x[start:stop], y[start:stop], z[start:stop]):
            block_groups, block_histograms = curves.block(d, keep, block_event, start, stop, first)
            groups += block_groups
            histograms.append(block_histograms)
        return groups, histograms

    n_q = len(quantities)
    n_curves = n_q * len(distances)
    ratios, extras = ratios_in_blocks(
        proxigram_blocks(event, x.size), block_curves, [edges.size - 1] * n_curves,
        bytes_per_ion=proxigram_bytes_per_ion(n_curves), n_threads=n_threads, cancel=cancel, purpose="proxigram",
    )  # fmt: skip
    return [
        curves.results(ratios[k * n_q : (k + 1) * n_q], [extra[k] for extra in extras]) for k in range(len(distances))
    ]


def multiplicity_feature_proxigrams(
    distances, x, y, z, mult, edges, *, event, exclude_cut: bool = False, cancel=None, n_threads=None
) -> list[MultiplicityProxigram]:
    """`multiplicity_feature_proxigram` for several signed distances (the union of the selected
    features and each feature on its own) in one pass over the ions: one proxigram per distance, each
    bit for bit what a pass of its own gives. `distances` come from `SignedDistance.build` on one
    grid and valid region (what the others share is computed once; any others work too, slower).
    Memory per extra curve: `proxigram_bytes_per_ion`."""
    mult = np.asarray(mult)
    edges = np.asarray(edges, dtype=np.float64)
    curves = _feature_proxigrams(
        list(distances), x, y, z, event, edges, lambda s, e: mult[s:e] > 1, None, exclude_cut, cancel, n_threads
    )
    result = []
    for n_ions, n_multi, err in curves:
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = n_multi / n_ions
        result.append(MultiplicityProxigram(edges=edges, fraction=fraction, n_ions=n_ions, fraction_err=err))
    return result


def multiplicity_feature_proxigram(
    distance: SignedDistance, x, y, z, mult, edges, *, event, exclude_cut: bool = False, cancel=None, n_threads=None
) -> MultiplicityProxigram:
    """PME over the signed distance to the surface of the selected features (`distance`), on the
    explicit `edges`: the ions in valid voxels, without those whose nearest surface point is at a cut
    edge with `exclude_cut`. Same quantities and error over events as `multiplicity_proxigram`
    (positive distance: inside the features)."""
    return multiplicity_feature_proxigrams(
        [distance], x, y, z, mult, edges, event=event, exclude_cut=exclude_cut, cancel=cancel, n_threads=n_threads
    )[0]


def concentration_feature_proxigrams(
    distances, x, y, z, species_index, target_species, edges, *, event, exclude_cut: bool = False,
    cancel=None, n_threads=None,
) -> list[ConcentrationProxigram]:  # fmt: skip
    """`concentration_feature_proxigram` for several signed distances in one pass over the ions, as
    `multiplicity_feature_proxigrams`."""
    species_index = np.asarray(species_index)
    targets = list(target_species) if isinstance(target_species, (list, tuple, np.ndarray)) else [target_species]
    edges = np.asarray(edges, dtype=np.float64)
    curves = _feature_proxigrams(
        list(distances), x, y, z, event, edges,
        lambda s, e: np.isin(species_index[s:e], targets), lambda s, e: species_index[s:e] >= 0,
        exclude_cut, cancel, n_threads,
    )  # fmt: skip
    result = []
    for n_ions, n_target, err in curves:
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = n_target / n_ions
        result.append(ConcentrationProxigram(edges=edges, fraction=fraction, n_ions=n_ions, fraction_err=err))
    return result


def concentration_feature_proxigram(
    distance: SignedDistance, x, y, z, species_index, target_species, edges, *, event, exclude_cut: bool = False,
    cancel=None, n_threads=None,
) -> ConcentrationProxigram:  # fmt: skip
    """The target species' concentration among the ranged ions (`species_index >= 0`) over the
    signed distance, as `multiplicity_feature_proxigram`; `target_species` one index or a list, as in
    `concentration_proxigram`."""
    return concentration_feature_proxigrams(
        [distance], x, y, z, species_index, target_species, edges, event=event, exclude_cut=exclude_cut, cancel=cancel,
        n_threads=n_threads,
    )[0]
