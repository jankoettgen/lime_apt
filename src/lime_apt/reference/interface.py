"""Reference: finding one flat interface and the profile across it (proxigram).

Tab "Interface analysis". Fast version: `lime_apt.analysis.interface` (`concentration_volume`,
`smooth_volume`, `isosurface_points`, `fit_plane`, `concentration_proxigram`) and, for PME as
the field, `lime_apt.analysis.multiplicity` (`multiplicity_volume`, `multiplicity_proxigram`).
Method: docs/user_guide.md#interface-method.

The steps: a field on a grid of voxels (7.1) -> smoothed (7.2) -> the points where it crosses a
threshold (7.3) -> a plane through those points (7.4) -> a fraction over the distance to that
plane (7.5). The PME field itself is in `lime_apt.reference.pme_volume`.
"""

import numpy as np

from lime_apt.reference.event_errors import bin_of, ratio_over_events
from lime_apt.reference.pme_volume import cube_edges


def concentration_volume(x, y, z, species_index, target_species, bin_size, min_counts=1):
    """Per voxel: ions of the target species / ranged ions, where at least `min_counts` ranged ions lie."""
    ranged = species_index >= 0
    position = np.column_stack([x, y, z])[ranged]
    is_target = np.isin(species_index[ranged], target_species)
    edges = [cube_edges(position[:, axis], bin_size) for axis in range(3)]
    count_volume = np.histogramdd(position, bins=edges)[0]
    target_volume = np.histogramdd(position[is_target], bins=edges)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        concentration = np.where(count_volume >= min_counts, target_volume / count_volume, np.nan)
    return {"x_edges": edges[0], "y_edges": edges[1], "z_edges": edges[2], "concentration": concentration, "count_volume": count_volume}


def gaussian_blur(volume, sigma_voxels):
    """`volume` convolved with a Gaussian of `sigma_voxels`, one axis after the other.

    weight(d) = exp(-d**2 / (2 sigma**2)) for whole voxel distances d up to 4 sigma, normalized
    to sum 1. Past its faces the volume is continued by its mirror image.
    """
    reach = int(4.0 * sigma_voxels + 0.5)
    distance = np.arange(-reach, reach + 1)
    weight = np.exp(-0.5 * (distance / sigma_voxels) ** 2)
    weight /= weight.sum()
    for axis in range(volume.ndim):
        pad = [(reach, reach) if a == axis else (0, 0) for a in range(volume.ndim)]
        mirrored = np.pad(volume, pad, mode="symmetric")
        volume = np.apply_along_axis(np.convolve, axis, mirrored, weight, mode="valid")
    return volume


def smooth_volume(volume, sigma, bin_size):
    """The field smoothed with a Gaussian of `sigma` nm, voxels without a value (NaN) left out.

    smoothed = blur(field with 0 in the empty voxels) / blur(1 where a voxel has a value)
    so an empty voxel neither counts as 0 nor gets a value itself (methods 7.2).
    """
    has_value = np.isfinite(volume)
    blurred = gaussian_blur(np.where(has_value, volume, 0.0), sigma / bin_size)
    weight = gaussian_blur(has_value.astype(float), sigma / bin_size)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(has_value & (weight > 0), blurred / weight, np.nan)


def isosurface_points(volume, x_edges, y_edges, z_edges, level):
    """The points between two neighboring voxel centers where the field crosses `level`.

    For neighbors with the values v0 and v1 on either side of the level, the crossing lies at the
    fraction t = (level - v0) / (v1 - v0) of the way from the first center to the second
    (linear interpolation, methods 7.3). Neighbors along x first, then y, then z.
    """
    centers = [(edges[:-1] + edges[1:]) / 2 for edges in (x_edges, y_edges, z_edges)]
    center = np.stack(np.meshgrid(*centers, indexing="ij"), axis=-1)  # [ix, iy, iz] -> (x, y, z)
    points = []
    for axis in range(3):
        all_but_last, all_but_first = [slice(None)] * 3, [slice(None)] * 3
        all_but_last[axis], all_but_first[axis] = slice(None, -1), slice(1, None)
        v0, v1 = volume[tuple(all_but_last)], volume[tuple(all_but_first)]  # each voxel and its neighbor along the axis
        p0, p1 = center[tuple(all_but_last)], center[tuple(all_but_first)]
        with np.errstate(invalid="ignore"):
            crosses = (v0 - level) * (v1 - level) < 0  # one above, one below; False where one is NaN
        t = (level - v0[crosses]) / (v1[crosses] - v0[crosses])
        points.append(p0[crosses] + t[:, None] * (p1[crosses] - p0[crosses]))
    return np.concatenate(points)


def fit_plane(points, orient_towards=None):
    """The plane with the smallest sum of squared distances to `points`.

    It passes through the centroid; its normal is the direction in which the points spread
    least: the last right singular vector of the centered points (methods 7.4). The sign of the
    normal is free; `orient_towards` is a point that shall lie on its positive side.
    """
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, singular_values, directions = np.linalg.svd(centered, full_matrices=False)
    normal = directions[-1]
    if orient_towards is not None and np.dot(normal, orient_towards - centroid) < 0:
        normal = -normal
    return {
        "centroid": centroid,
        "normal": normal,
        "rms_distance": np.sqrt(np.mean((centered @ normal) ** 2)),
        "singular_values": singular_values,
    }


def proxigram(x, y, z, event, counts, plane, bin_width=0.5):
    """Fraction of the ions for which `counts` is True, over the signed distance to the plane.

    distance = (position - centroid) . normal, in bins of `bin_width` nm from the smallest
    distance on. `counts` is "belongs to a multiple event" for the PME proxigram, "is of the
    target species" for the concentration proxigram (there over the ranged ions only: pass them).
    Error over events (methods 4.5).
    """
    distance = (np.column_stack([x, y, z]) - plane["centroid"]) @ plane["normal"]
    n_bins = max(int(np.ceil((distance.max() - distance.min()) / bin_width)), 1)
    edges = distance.min() + np.arange(n_bins + 1) * bin_width
    n_ions = np.histogram(distance, bins=edges)[0]
    n_counted = np.histogram(distance[counts], bins=edges)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = n_counted / n_ions
    _, fraction_err = ratio_over_events(event, counts, bin_index=bin_of(distance, edges), n_bins=n_bins)
    return {"edges": edges, "fraction": fraction, "n_ions": n_ions, "fraction_err": fraction_err}
