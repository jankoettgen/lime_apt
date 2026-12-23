"""Interface analysis: scalar fields on a regular grid over the reconstruction volume, the plane
through their isosurface and the proxigram across it.

Until issue #36 this module was `lime_apt.analysis.fields`; renamed because that was one letter
from `lime_apt.analysis.field`, the electric field from charge state ratios.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from lime_apt.analysis.event_ratio import (
    _groups,
    histogram_bin_index,
    ratio_from_group_blocks,
    ratio_over_event_blocks,
)
from lime_apt.core.events import EVENT_BLOCK, event_blocks, events_in_order
from lime_apt.core.histogram import count_volumes, extremes_in_blocks
from lime_apt.core.threads import (
    free_memory_bytes,
    memory_reserve_bytes,
    ordered_map,
    thread_count,
)


# scipy.ndimage's __init__.py eagerly imports connected-component labeling
# (_ni_label), whose native DLL is blocked on this machine by the same
# application control policy that blocks the venv wrapper executables and
# scipy.stats; gaussian_filter itself doesn't
# need it. Try the normal public import first, since it works on every
# other machine; fall back to the private submodule (only known to work
# here, and liable to move or disappear in a future scipy release without
# warning, since it isn't public API) only if that fails.
#
# The import happens in the call, so that importing this module (and with it the 3D PME kernel,
# `lime_apt.analysis.pme3d`) loads no SciPy (issue #147).
def gaussian_filter(*args, **kwargs):
    """`scipy.ndimage.gaussian_filter`, imported when first called."""
    try:
        from scipy.ndimage import gaussian_filter as _gaussian_filter
    except ImportError:
        from scipy.ndimage._filters import gaussian_filter as _gaussian_filter
    return _gaussian_filter(*args, **kwargs)


def _cube_edges(values: np.ndarray, bin_size: float) -> np.ndarray:
    return _cube_edges_between(values.min(), values.max(), bin_size)


def _cube_edges_between(lo, hi, bin_size: float) -> np.ndarray:
    """`_cube_edges` from the extremes `lo`, `hi` (NumPy scalars of the values' dtype, as `min()`
    and `max()` return them: the arithmetic below then runs in the same precision)."""
    n_bins = max(int(np.ceil((hi - lo) / bin_size)), 1)
    return lo + np.arange(n_bins + 1) * bin_size


@dataclass
class ConcentrationVolume:
    """Local concentration field of one or more target species on a regular 3D grid.

    `x_edges`/`y_edges`/`z_edges` are the bin edges (nm) along each axis,
    cubes of `bin_size` covering the (ROI-restricted, ranged-ion) data's
    own bounding box — the same convention as
    `lime_apt.analysis.multiplicity.MultiplicityVolume`.
    `count_volume` is the total *ranged* ion count per voxel (unranged and
    ambiguous ions, `species_index < 0`, are excluded from both this and
    `concentration`, the same convention `lime_apt.analysis.composition`
    uses); `concentration` is the target species' fraction of that count,
    `NaN` where `count_volume < min_counts`.
    """

    x_edges: np.ndarray
    y_edges: np.ndarray
    z_edges: np.ndarray
    concentration: np.ndarray
    count_volume: np.ndarray


@dataclass
class ConcentrationCounts:
    """The two ion counts per voxel a `ConcentrationVolume` is built from (`concentration_counts`):
    `count_volume`, the ranged ions, and `target_volume`, those of the target species, on the grid
    `x_edges`/`y_edges`/`z_edges`. They do not depend on `min_counts`
    (`concentration_volume_from_counts`)."""

    x_edges: np.ndarray
    y_edges: np.ndarray
    z_edges: np.ndarray
    count_volume: np.ndarray
    target_volume: np.ndarray


def _target_mask(species: np.ndarray, target_species) -> np.ndarray:
    if isinstance(target_species, (list, tuple, np.ndarray)):
        return np.isin(species, target_species)
    return species == target_species


def concentration_counts(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    species_index: np.ndarray,
    target_species: int | list[int],
    bin_size: float,
    roi: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
    *,
    block_size: int | None = None,
    n_threads: int | None = None,
    cancel=None,
) -> ConcentrationCounts:
    """The voxel counts of `concentration_volume` (same grid, same `roi` convention).

    In blocks of `block_size` ions (None: `VOLUME_BLOCK`) on a thread pool (`lime_apt.core.histogram.count_volumes`; `n_threads` None
    chooses from the free memory, `cancel` is checked before every block): the grid comes from
    the extremes of the ranged ions, taken per block, and the counts are whole numbers -- both
    bit-identical to taking them over all ranged ions at once. No copy of the ranged ions'
    coordinates is made.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)
    species_index = np.asarray(species_index)

    if roi is not None:
        (x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi) = roi
        in_roi = (
            (x >= x_lo) & (x <= x_hi)
            & (y >= y_lo) & (y <= y_hi)
            & (z >= z_lo) & (z <= z_hi)
        )
        x, y, z, species_index = x[in_roi], y[in_roi], z[in_roi], species_index[in_roi]

    found = extremes_in_blocks(
        (x, y, z), lambda start, stop: species_index[start:stop] >= 0, block_size=block_size, n_threads=n_threads, cancel=cancel
    )
    if found is None:
        x[:0].min()  # no ranged ion: the ValueError `min()` of an empty selection raises
    lowest, highest = found
    edges = [_cube_edges_between(lo, hi, bin_size) for lo, hi in zip(lowest, highest, strict=True)]

    def selections(start, stop):
        species = species_index[start:stop]
        ranged = species >= 0
        return ranged, ranged & _target_mask(species, target_species)

    count_volume, target_volume = count_volumes(
        x, y, z, edges, selections, block_size=block_size, n_threads=n_threads, cancel=cancel
    )
    return ConcentrationCounts(*edges, count_volume, target_volume)


def concentration_volume_from_counts(counts: ConcentrationCounts, min_counts: int = 1) -> ConcentrationVolume:
    """`concentration_volume` from its voxel counts."""
    with np.errstate(divide="ignore", invalid="ignore"):
        concentration = np.where(
            counts.count_volume >= min_counts, counts.target_volume / counts.count_volume, np.nan
        )
    return ConcentrationVolume(
        x_edges=counts.x_edges,
        y_edges=counts.y_edges,
        z_edges=counts.z_edges,
        concentration=concentration,
        count_volume=counts.count_volume,
    )


def concentration_volume(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    species_index: np.ndarray,
    target_species: int | list[int],
    bin_size: float,
    roi: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
    min_counts: int = 1,
) -> ConcentrationVolume:
    """Local concentration of `target_species` on a regular grid of `bin_size`-nm cubes.

    `x`/`y`/`z` are the per-ion reconstruction coordinates (nm);
    `species_index` is per-ion, as from `lime_apt.io.rrng.assign_species`.
    `target_species` is a single species index, or a list of them (their
    counts are summed as one "target" before dividing) — e.g. all species
    containing a given element. Built the same way as
    `lime_apt.analysis.multiplicity.multiplicity_volume`: two
    `numpy.histogramdd` calls on the same edges (one over the target
    species, one over all ranged ions), divided elementwise, `min_counts`
    (default 1) setting voxels below that ranged-ion count to `NaN`.

    `roi`, if given, is a cuboid `((x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi))`
    in reconstruction coordinates; ions outside it are dropped before
    anything else (including before the grid edges are chosen, so the grid
    covers just the ROI, not the whole specimen). This matters for anything but
    the simplest single-interface specimen: a layered system has *several*
    interfaces, and without restricting to one layer's neighborhood first,
    a later plane fit through "the" interface (the planar-approximation
    approach to a signed distance field) would fit through ions from every
    interface at once and average them into one meaningless plane.
    """
    counts = concentration_counts(x, y, z, species_index, target_species, bin_size, roi)
    return concentration_volume_from_counts(counts, min_counts)


def smooth_volume(volume: np.ndarray, sigma: float, bin_size: float) -> np.ndarray:
    """Gaussian-smooth a scalar field on a regular grid, `NaN`-aware.

    `volume` is a 3D array on a regular grid of `bin_size`-nm cubes — e.g.
    `ConcentrationVolume.concentration`, or
    `lime_apt.analysis.multiplicity.MultiplicityVolume.pme_volume`,
    which this is equally meant to run on. `sigma` is given in nm and
    converted to voxels (`sigma / bin_size`) before calling
    `scipy.ndimage.gaussian_filter`, since the grid's physical spacing
    isn't 1 voxel = 1 nm.

    For `pme_volume` specifically, see docs/user_guide.md#interface-why-smooth ("Why
    smoothing before the plane fit is necessary") for why this is not a cosmetic step: local
    PME shot noise between neighboring voxels routinely exceeds a real
    interface's own signal by close to an order of magnitude, and without
    this smoothing `app.interface_view`'s isosurface (and the plane fit
    through it) mostly tracks that noise instead of the interface.
    Relatedly, the validity mask is deliberately reapplied *after*
    convolution below — a fixed defect, not a style choice: skipping that
    step silently dilates the valid region outward by roughly the kernel's
    reach at every boundary voxel (see the worked example further down).

    `NaN` voxels (e.g. from `min_counts` in `concentration_volume`/
    `multiplicity_volume`) are handled properly rather than pulling
    smoothed values towards zero near them: this is normalized
    convolution — `volume` with `NaN` replaced by 0 and a parallel 0/1
    validity mask are each Gaussian-filtered with the same `sigma`, and the
    result is their ratio, normalized by how much *valid* weight actually
    contributed at each voxel rather than by the full kernel weight.
    Without this, naively filtering `NaN`-replaced-by-zero data would count
    missing voxels as if they measured exactly zero, biasing every smoothed
    value near a gap downward.

    The *original* validity mask is also reapplied to the result: an
    already-`NaN` voxel stays `NaN`, however much valid weight from its
    neighbors reaches it (equivalently, a voxel that was `NaN` before
    smoothing has no self-contribution to its own `smoothed_weight`, but
    neighboring valid voxels within reach of the kernel still do, so
    `smoothed_weight > 0` alone is not "this voxel itself was valid" —
    without also gating on the original mask, smoothing dilates the valid
    region outward by roughly the kernel's reach at every boundary voxel,
    each pass at most one `sigma`. For a probe whose valid region isn't a
    box to begin with — a conical APT specimen's `pme_volume`/`concentration`
    being the motivating case — that dilation is anything but uniform:
    filling in a curved or tapered boundary's surrounding cuboid makes the
    smoothed geometry visibly boxier than the specimen actually is, most
    noticeably near a narrow apex or a very slanted flank, exactly where
    the true valid region occupies only a small fraction of the kernel's
    reach. Confirmed directly: smoothing a 4×4×4 valid cube inside an
    otherwise-`NaN` 20×20×20 grid at `sigma_voxels=2.0` (kernel reach ≈ 4·2
    = 8 voxels — comparable to the grid itself) turned all 8000 voxels
    finite before this mask was reapplied, versus the correct 64.
    `smoothed_weight > 0` is kept alongside the mask rather than dropped —
    it still matters for a voxel that *was* valid but sits at a `sigma`
    large enough, relative to `float64` precision, that even its own
    self-weight underflows to exactly 0.0, though that is a considerably
    more remote edge case than the dilation above.

    This is the delocalization step of the legacy application, and this
    function's `sigma` is deliberately not compatible with it: the legacy
    code's own comment states `sigma = binSize/2`, but the kernel it
    actually computes is `exp(-d^2*2/binSize)`, which matches neither that
    stated sigma nor any dimensionally consistent Gaussian at all — the
    legacy paper/comment and the legacy code disagree with each other, not
    just with the correct formula used here (the legacy kernel is
    available as `legacy_delocalization=True`).
    """
    volume = np.asarray(volume, dtype=np.float64)
    sigma_voxels = sigma / bin_size

    valid = np.isfinite(volume)
    filled = np.where(valid, volume, 0.0)

    smoothed_data = gaussian_filter(filled, sigma_voxels)
    smoothed_weight = gaussian_filter(valid.astype(np.float64), sigma_voxels)

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(valid & (smoothed_weight > 0), smoothed_data / smoothed_weight, np.nan)


def isosurface_points(
    volume: np.ndarray,
    edges_x: np.ndarray,
    edges_y: np.ndarray,
    edges_z: np.ndarray,
    level: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Points where `volume` crosses `level`, as an `(N, 3)` array of world coordinates, plus a per-axis crossing count.

    `volume` is a 3D array on the grid defined by `edges_x`/`edges_y`/
    `edges_z` (bin edges, as returned by `concentration_volume`/
    `lime_apt.analysis.multiplicity.multiplicity_volume` alongside
    their scalar field); values live at voxel centers, one shorter than
    the edges along each axis, matching `volume`'s shape.

    Every grid edge in x, y and z between two adjacent voxel centers is
    checked for a sign change of `value - level`; where one occurs, the
    crossing point is linearly interpolated along that edge, the other two
    coordinates held at the voxel centers either side share. This is
    vectorized over the whole grid — the only Python-level loop is over
    the 3 axis directions, not over voxels or edges. An edge with a `NaN`
    at either end produces no crossing, regardless of the other end's
    value (there is nothing to interpolate against).

    Returns `(points, axis_counts)`: `points` as above, and `axis_counts`
    an `(3,)` integer array counting how many of those points came from an
    x-, y- and z-direction edge respectively (in that order). For a
    well-resolved, planar interface, crossings concentrate on whichever
    axis is most nearly perpendicular to it — a field that instead varies
    just as sharply *within* the interface as across it produces crossings
    on the in-plane edges too, spreading `axis_counts` toward a roughly
    even three-way split; near-equal counts on all three axes are the
    signature of isotropic noise dominating over any real interface signal,
    a case `fit_plane`'s SVD has no way to detect on its own (it fits
    *some* plane through whatever points it is given, plane or not — see
    `Plane.rms_distance` for the complementary check on the fit itself).

    This deliberately does not build a triangle mesh (no marching cubes,
    no `scikit-image` dependency): `fit_plane` only needs points, and the
    planar-approximation path this feeds exists specifically to avoid the
    full mesh pipeline (an isosurface mesh from
    `skimage.measure.marching_cubes` and signed distances to it) for the
    common case of an
    interface flat enough that a mesh is more machinery than the problem
    needs.
    """
    volume = np.asarray(volume)
    edges_x = np.asarray(edges_x)
    edges_y = np.asarray(edges_y)
    edges_z = np.asarray(edges_z)

    cx = (edges_x[:-1] + edges_x[1:]) / 2
    cy = (edges_y[:-1] + edges_y[1:]) / 2
    cz = (edges_z[:-1] + edges_z[1:]) / 2
    coords = np.meshgrid(cx, cy, cz, indexing="ij")

    parts = []
    axis_counts = np.zeros(3, dtype=np.int64)
    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(None, -1)
        sl1[axis] = slice(1, None)
        sl0 = tuple(sl0)
        sl1 = tuple(sl1)

        v0, v1 = volume[sl0], volume[sl1]
        valid = np.isfinite(v0) & np.isfinite(v1)
        crosses = valid & ((v0 - level) * (v1 - level) < 0)
        axis_counts[axis] = int(np.count_nonzero(crosses))

        t = (level - v0[crosses]) / (v1[crosses] - v0[crosses])

        columns = []
        for a in range(3):
            c0 = coords[a][sl0][crosses]
            if a == axis:
                c1 = coords[a][sl1][crosses]
                columns.append(c0 + t * (c1 - c0))
            else:
                columns.append(c0)
        parts.append(np.stack(columns, axis=-1))

    return np.concatenate(parts, axis=0), axis_counts


@dataclass
class Plane:
    """Best-fit plane through a point cloud.

    `centroid` and unit `normal` define the plane; `rms_distance` is the
    root-mean-square perpendicular distance of the input points to it, in
    the same units as the points (nm); `singular_values` are the three
    singular values from the fit, largest first — see `fit_plane` for what
    they mean.

    Unless `fit_plane`'s `orient_towards` was given, `normal`'s *sign* is
    arbitrary: SVD determines the normal's axis, not which of its two
    directions is "up". Left unset, that sign can flip between calls on
    slightly different point sets — a few points added or removed can tip
    it the other way — with nothing to flag that it happened. Anything
    built on `signed_distance_to_plane` downstream (a proxigram, say) would
    then mirror its distance axis silently, not error out, since a flipped
    sign is just as valid a plane as the original. Pass `orient_towards`
    to fix the sign to something meaningful instead of leaving it to
    whatever SVD happened to return; the usual choice is a point on the
    side of higher concentration of whatever species defines the interface.

    A large `rms_distance` relative to the grid's `bin_size` means the
    interface these points came from isn't planar (curved, faceted, or
    simply not one interface at all — see `roi` in `concentration_volume`),
    and the fitted plane is not a meaningful summary of it; check
    `rms_distance` against `bin_size` before trusting `normal` or using it
    for `signed_distance_to_plane`.
    """

    centroid: np.ndarray
    normal: np.ndarray
    rms_distance: float
    singular_values: np.ndarray


def fit_plane(points: np.ndarray, orient_towards: np.ndarray | None = None) -> Plane:
    """Best-fit plane through `points` (shape `(N, 3)`), via SVD.

    The centroid is subtracted, then `numpy.linalg.svd` decomposes the
    centered points; the singular vector for the *smallest* singular value
    is the direction of least spread in the point cloud — the plane's
    normal — and the plane is the one through the centroid perpendicular
    to it.

    SVD (total least squares / orthogonal regression) is used rather than
    an ordinary regression (e.g. fitting `z = a*x + b*y + c`) because it
    minimizes the *perpendicular* distance from each point to the plane,
    not the distance measured along one arbitrarily chosen axis. Ordinary
    regression's residual axis is a modeling choice, not a property of
    the interface, and it actively breaks down for a steep interface: a
    plane close to parallel with the regression axis makes tiny x/y
    changes correspond to huge predicted-z changes, and the fit degrades
    or fails outright as the plane approaches vertical. SVD has no
    preferred axis, so it gives a correct normal regardless of the
    interface's orientation, including steep ones.

    SVD only determines the normal's *axis*; by itself it does not say
    which of the two opposite directions along it to call `normal` (see
    `Plane`). `orient_towards`, if given, resolves that: it is a point in
    space — the normal is flipped if needed so it points from the centroid
    towards it — which also covers "a direction" (pass `centroid +
    direction` for pure directional intent, independent of distance). The
    usual choice is a point on the side of higher concentration of
    whatever species defines the interface, so `normal` consistently
    points from the low- towards the high-concentration side across a
    whole analysis.

    See `Plane` for how to judge the fit via `rms_distance`.
    """
    points = np.asarray(points, dtype=np.float64)
    centroid = points.mean(axis=0)
    centered = points - centroid

    _, singular_values, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]

    if orient_towards is not None:
        reference = np.asarray(orient_towards, dtype=np.float64) - centroid
        if np.dot(normal, reference) < 0:
            normal = -normal

    distances = centered @ normal
    rms_distance = float(np.sqrt(np.mean(distances**2)))

    return Plane(
        centroid=centroid,
        normal=normal,
        rms_distance=rms_distance,
        singular_values=singular_values,
    )


def signed_distance_to_plane(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, plane: Plane
) -> np.ndarray:
    """Signed perpendicular distance of points `(x, y, z)` to `plane`.

    Positive on the side `plane.normal` points to, negative on the other;
    zero exactly on the plane. `x`/`y`/`z` broadcast against each other, as
    for per-ion reconstruction coordinate arrays.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)
    points = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
    return (points - plane.centroid) @ plane.normal


# Half-width, in voxels, of the slab on each side of the plane over which
# `orient_plane_towards_higher_field` compares the field.
ORIENT_BAND_VOXELS = 3.0


def orient_plane_towards_higher_field(
    plane: Plane,
    field: np.ndarray,
    edges_x: np.ndarray,
    edges_y: np.ndarray,
    edges_z: np.ndarray,
    band: float | None = None,
) -> Plane:
    """`plane` with its normal pointing to the side where `field` is higher (issue #110).

    `fit_plane` leaves the sign of the normal to the SVD, so a proxigram over the signed distance
    could mirror itself between runs and the reader could not tell which side is positive. The
    criterion used here: the mean of `field` over the valid (finite) voxels within `band` nm of the
    plane on its positive side against the mean on its negative side; the normal is flipped if the
    negative side's is higher. `field` is the one the plane was fit to -- smoothed, and without the
    voxels left out -- so the side is the one the interface is defined by: the enriched side of a
    concentration field, the side of the higher local PME. The mean is taken near the plane, not
    over the whole grid: far from it a specimen can hold other features (another layer) that say
    nothing about this interface, and the voxels at the plane are those the fit rests on. Every voxel
    has the same volume, so the means are unweighted. `band` defaults to `ORIENT_BAND_VOXELS` voxel
    widths; the result only needs the sign of a difference that is large wherever there is an
    interface to speak of.

    Where the means cannot decide -- no valid voxel in the band on one side, or equal means -- the
    whole grid is tried, and if that does not decide either (no valid voxel at all, a constant
    field), the normal gets a fixed sign: its component of largest size positive. Either way the
    result does not depend on the sign the fit returned. Only the sign of `normal` changes;
    `centroid`, `rms_distance` and `singular_values` are the input's, bit for bit.
    """
    edges = [np.asarray(e, dtype=np.float64) for e in (edges_x, edges_y, edges_z)]
    field = np.asarray(field, dtype=np.float64)
    centres = [(e[:-1] + e[1:]) / 2 for e in edges]
    if band is None:
        band = ORIENT_BAND_VOXELS * float(edges[0][1] - edges[0][0])
    normal = plane.normal
    # signed distance of every voxel centre, one grid-sized array (no meshgrid)
    distance = (
        (centres[0] - plane.centroid[0])[:, None, None] * normal[0]
        + (centres[1] - plane.centroid[1])[None, :, None] * normal[1]
        + (centres[2] - plane.centroid[2])[None, None, :] * normal[2]
    )
    valid = np.isfinite(field)

    def difference(limit: float) -> float | None:
        """Mean on the positive side minus the mean on the negative side within `limit`; None if a
        side has no valid voxel."""
        near = valid & (np.abs(distance) <= limit)
        above, below = near & (distance > 0), near & (distance < 0)
        if not above.any() or not below.any():
            return None
        return float(field[above].mean() - field[below].mean())

    decided = difference(band)
    if decided is None or decided == 0.0:
        decided = difference(float("inf"))
    if decided is None or decided == 0.0:
        flip = bool(normal[np.argmax(np.abs(normal))] < 0)
    else:
        flip = decided < 0
    if not flip:
        return plane
    return Plane(
        centroid=plane.centroid,
        normal=-plane.normal,
        rms_distance=plane.rms_distance,
        singular_values=plane.singular_values,
    )


def default_proxigram_edges(distance_blocks: Iterable[np.ndarray], bin_width: float = 0.5) -> np.ndarray:
    """Edges of `bin_width` from the smallest distance on, covering the largest -- the default of
    both proxigrams, from the extremes of all blocks (an empty set raises, as `min` of no
    distances did)."""
    lo = hi = None
    for distance in distance_blocks:
        if distance.size:
            lo = distance.min() if lo is None else np.minimum(lo, distance.min())
            hi = distance.max() if hi is None else np.maximum(hi, distance.max())
    if lo is None:
        np.zeros(0).min()  # raises the ValueError the whole-array `min` raised
    n_bins = max(int(np.ceil((hi - lo) / bin_width)), 1)
    return lo + np.arange(n_bins + 1) * bin_width


def histogram_in_blocks(
    value_blocks: Callable[[], Iterable[np.ndarray]], bins
) -> tuple[np.ndarray, np.ndarray]:
    """`np.histogram(values, bins)` for values delivered in blocks (`value_blocks()` is called
    once, or twice for a bin count), bit-identical to one call over all of them: explicit edges
    count each block on them; a bin count first takes the extremes of all blocks and then counts
    every block with them as `range`, which is what one call does with the extremes it finds."""
    if np.ndim(bins) == 0:
        lowest = highest = None
        for values in value_blocks():
            if values.size:
                lo, hi = values.min(), values.max()
                lowest = lo if lowest is None else np.minimum(lowest, lo)
                highest = hi if highest is None else np.maximum(highest, hi)
        if lowest is None:
            return np.histogram(np.zeros(0), bins=bins)
        value_range = (lowest, highest)
    else:
        value_range = None
    counts = edges = None
    for values in value_blocks():
        block_counts, edges = np.histogram(values, bins=bins, range=value_range)
        counts = block_counts if counts is None else counts + block_counts
    if counts is None:
        return np.histogram(np.zeros(0), bins=bins, range=value_range)
    return counts, edges


def proxigram_blocks(event: np.ndarray, n: int) -> list[tuple[int, int]]:
    """`(start, stop)` ranges for computing a proxigram in blocks (issue #51): whole events
    (`event_blocks`) when `event` is in order, else everything at once.

    No range is a single ion unless there is only one ion: the distance of a lone point goes
    through another NumPy path (a dot product instead of the matrix-vector product), whose last
    bit can differ; a single ion left over at the end joins the block before it. Every other
    block size gives the distances bit for bit as one call over all ions (checked on 215 random
    partitions)."""
    if n == 0:
        return []
    if not events_in_order(event):
        return [(0, n)]
    blocks = list(event_blocks(event, max(EVENT_BLOCK, 2)))
    if len(blocks) > 1 and blocks[-1][1] - blocks[-1][0] == 1:
        blocks[-2:] = [(blocks[-2][0], blocks[-1][1])]
    return blocks


# Memory of one thread computing one block of a proxigram (`proxigram_one_pass`): the block's
# distances, bin indices and (bin, event) groups (measured on a dataset of 122 million ions: about 0.1 GiB per
# thread at 4 million ions).
PROXIGRAM_BYTES_PER_ION = 32
# Kept (bin, event) groups: two float64 sums and an int64 bin each; at most one group per ion.
PROXIGRAM_GROUP_BYTES = 24


def proxigram_one_pass(
    blocks: list[tuple[int, int]],
    block_values: Callable[[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]],
    edges: np.ndarray,
    *,
    n_threads: int | None = None,
    keep_groups: bool | None = None,
    cancel=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(n_ions, n_selected, ratio_err)` of a proxigram on the explicit `edges` (issue #68).

    `block_values(start, stop)` gives the block's ions taken into account: their values (the
    signed distance), whether each is selected (the numerator) and its event. Per block, on a
    thread pool (`n_threads`, None: from the free memory): the two histograms and the (bin, event)
    groups (`_groups`) -- the same calls on the same blocks as `histogram_in_blocks` and
    `ratio_over_event_blocks` make, combined in block order (`ratio_from_group_blocks`), so the
    result is bit-identical to theirs. The groups are kept for the error's second pass instead
    of going over the ions again (`keep_groups`; None: when the free memory, less the reserve
    (`memory_reserve_bytes`), holds one group per ion, `PROXIGRAM_GROUP_BYTES` each, and 1 GiB for
    the threads -- else the groups are computed a second time, with the same result). `cancel` is checked before every block.
    """
    n_bins = edges.size - 1
    n_ions = sum(stop - start for start, stop in blocks)
    group_bytes = PROXIGRAM_GROUP_BYTES * n_ions
    if keep_groups is None:
        free = free_memory_bytes()
        keep_groups = free is None or free - memory_reserve_bytes() >= group_bytes + 2**30
    if n_threads is None:
        block = max((stop - start for start, stop in blocks), default=1)
        n_threads = thread_count(
            PROXIGRAM_BYTES_PER_ION * block, fixed_bytes=group_bytes if keep_groups else 0, n_blocks=len(blocks),
            purpose="proxigram",
        )
    counts = []

    def one_pass(with_histograms: bool):
        def per_block(block):
            values, selected, event = block_values(*block)
            groups = _groups(np.asarray(event), selected, None, histogram_bin_index(values, edges), n_bins)
            if not with_histograms:
                return None, groups
            return (np.histogram(values, bins=edges)[0], np.histogram(values[selected], bins=edges)[0]), groups

        for histograms, groups in ordered_map(per_block, blocks, n_threads, cancel):
            if histograms is not None:
                counts.append(histograms)
            yield groups

    if keep_groups:
        kept = list(one_pass(True))
        ratio = ratio_from_group_blocks(lambda: kept, n_bins)
    else:
        passes = iter((True, False))
        ratio = ratio_from_group_blocks(lambda: one_pass(next(passes)), n_bins)
    n_all = n_selected = None
    for h_all, h_selected in counts:  # in block order, as `histogram_in_blocks` adds them
        n_all = h_all if n_all is None else n_all + h_all
        n_selected = h_selected if n_selected is None else n_selected + h_selected
    if n_all is None:
        n_all = n_selected = np.histogram(np.zeros(0), bins=edges)[0]
    return n_all, n_selected, ratio.ratio_err


@dataclass
class ConcentrationProxigram:
    """Target species' local concentration as a function of signed distance to an interface plane.

    `edges` are the distance bin edges (nm, same sign convention as
    `signed_distance_to_plane` — negative on one side of the plane,
    positive on the other, according to the plane's `normal`). `n_ions[k]`
    is the *ranged* ion count in bin `k` (unranged/ambiguous ions,
    `species_index < 0`, are excluded from both this and `fraction`, the
    same convention `concentration_volume` uses); `fraction[k]` is the
    target species' share of that count; `fraction_err` is its statistical
    error over events, as for `lime_apt.analysis.multiplicity.
    MultiplicityProxigram.fraction_err` (`lime_apt.analysis.event_ratio.
    ratio_over_events`, each event contributing only its ranged ions in that
    bin; docs/user_guide.md#statistics-local). NaN for a bin with fewer than
    two contributing events.
    """

    edges: np.ndarray
    fraction: np.ndarray
    n_ions: np.ndarray
    fraction_err: np.ndarray


def concentration_proxigram(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    species_index: np.ndarray,
    target_species: int | list[int],
    plane: Plane | None,
    bins: int | np.ndarray | None = None,
    *,
    event: np.ndarray,
    cancel=None,
    ion_mask=None,
    position=None,
) -> ConcentrationProxigram:
    """Target species' concentration over signed distance to `plane`, binned.

    The concentration analog of `lime_apt.analysis.multiplicity.
    multiplicity_proxigram`: same distance binning and error formula, but
    counting `target_species` among *ranged* ions (`species_index >= 0`,
    from `lime_apt.io.rrng.assign_species`) instead of ions of multiple events
    among all ions. `target_species` is a single species index or a list
    of them, as in `concentration_volume`. `bins` defaults the same way —
    0.5 nm-wide edges covering the ranged ions' own distance range. `event`
    is the per-ion event index, for `fraction_err`. `ion_mask`, if given, is a function `(x, y, z) ->
    bool array` called per block: the ions for which it is False are left out altogether, as if they
    were not in the arrays (as for `lime_apt.analysis.multiplicity.multiplicity_proxigram`; issue
    #111). `position`, if given, is a function `(x, y, z) -> float array` called per block that
    replaces the signed distance to `plane` (which may then be None), as for `multiplicity_proxigram`:
    the cylinder profile of `lime_apt.analysis.cylinder` (issue #127). On explicit edges the
    ions are gone through once, on threads (`proxigram_one_pass`, issue #68), and `cancel` is
    checked before every block there (`lime_apt.core.pairs.Cancelled`).
    """
    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)
    species_index = np.asarray(species_index)
    event = np.asarray(event)

    # In blocks of whole events (issue #51), each block's distances computed and dropped: over
    # all ions at once, the stacked coordinates and the float64 distances took gigabytes.
    blocks = proxigram_blocks(event, x.size)

    def ranged_ions(start, stop):
        """A block's ranged ions' distances, species and events, without those `ion_mask` leaves out."""
        ranged = species_index[start:stop] >= 0
        if ion_mask is not None:
            ranged &= ion_mask(x[start:stop], y[start:stop], z[start:stop])
        if position is not None:
            distance = position(x[start:stop], y[start:stop], z[start:stop])
        else:
            distance = signed_distance_to_plane(x[start:stop], y[start:stop], z[start:stop], plane)
        return distance[ranged], species_index[start:stop][ranged], event[start:stop][ranged]

    def ranged_blocks():
        """Per block: the ranged ions' distances, species and events."""
        for start, stop in blocks:
            yield ranged_ions(start, stop)

    def is_target(species_r):
        if isinstance(target_species, (list, tuple, np.ndarray)):
            return np.isin(species_r, target_species)
        return species_r == target_species

    if bins is None:
        bins = default_proxigram_edges(d for d, _, _ in ranged_blocks())

    if np.ndim(bins) == 1:
        # explicit edges (the views' case): one pass, on threads (issue #68)
        edges = np.histogram(np.zeros(0), bins=bins)[1]

        def block_values(start, stop):
            distance_r, species_r, event_r = ranged_ions(start, stop)
            return distance_r, is_target(species_r), event_r

        n_ions, n_target, fraction_err = proxigram_one_pass(blocks, block_values, edges, cancel=cancel)
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = n_target / n_ions
        return ConcentrationProxigram(edges=edges, fraction=fraction, n_ions=n_ions, fraction_err=fraction_err)

    n_ions, edges = histogram_in_blocks(lambda: (d for d, _, _ in ranged_blocks()), bins)
    n_target, _ = histogram_in_blocks(lambda: (d[is_target(s)] for d, s, _ in ranged_blocks()), edges)

    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = n_target / n_ions
    fraction_err = ratio_over_event_blocks(
        lambda: (
            (event_r, is_target(species_r), None, histogram_bin_index(distance_r, edges))
            for distance_r, species_r, event_r in ranged_blocks()
        ),
        n_bins=edges.size - 1,
    ).ratio_err

    return ConcentrationProxigram(
        edges=edges, fraction=fraction, n_ions=n_ions, fraction_err=fraction_err
    )
