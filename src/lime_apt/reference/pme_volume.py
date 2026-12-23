"""Reference: local PME on a 3D grid, and its profile along one axis.

Tab "3D PME volume". Fast version: `lime_apt.analysis.multiplicity.multiplicity_volume` and
`multiplicity_profile`; in the 2D mode `multiplicity_map_counts`, `multiplicity_map_from_counts`
and `multiplicity_map_profile`; the depth axis comes from `lime_apt.analysis.depth`.
Method: docs/user_guide.md#volume-3d-local-pme (PME), docs/user_guide.md#statistics-local (error of a local
fraction) and docs/user_guide.md#volume-3d-rendering (rendering).
"""

import warnings

import numpy as np

from lime_apt.reference.event_errors import bin_of, ratio_over_events


def cube_edges(values, bin_size):
    """Edges of cubes of `bin_size` nm from the smallest value up to past the largest."""
    lowest = values.min()
    n_bins = max(int(np.ceil((values.max() - lowest) / bin_size)), 1)
    return lowest + np.arange(n_bins + 1) * bin_size


def multiplicity_volume(x, y, z, mult, event, bin_size, min_counts=1, selected=None):
    """Per voxel: PME = ions of multiple events / all ions, where at least `min_counts` ions lie.

    The error of each voxel is taken over events (methods 4.5): an event whose ions fall into
    several voxels counts in each of them with the ions it has there.

    `selected`, a boolean per ion, restricts both counts and the error to the selected ions
    (methods 3.1, "Local PME of a selection"): each keeps the multiplicity of its whole event,
    and the grid stays that of all ions.
    """
    selected = np.ones(len(mult), dtype=bool) if selected is None else np.asarray(selected)
    edges = [cube_edges(np.asarray(v), bin_size) for v in (x, y, z)]
    position = np.column_stack([x, y, z])
    count_volume = np.histogramdd(position[selected], bins=edges)[0]
    multiple_volume = np.histogramdd(position[selected & (mult > 1)], bins=edges)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        pme_volume = np.where(count_volume >= min_counts, multiple_volume / count_volume, np.nan)

    shape = count_volume.shape
    voxel = np.ravel_multi_index([bin_of(v, e) for v, e in zip((x, y, z), edges, strict=True)], shape)
    voxel = np.where(selected, voxel, -1)  # an ion not selected is in no voxel
    _, error = ratio_over_events(event, mult > 1, bin_index=voxel, n_bins=count_volume.size)
    pme_err_volume = np.where(np.isnan(pme_volume), np.nan, error.reshape(shape))
    return {
        "x_edges": edges[0],
        "y_edges": edges[1],
        "z_edges": edges[2],
        "pme_volume": pme_volume,
        "count_volume": count_volume,
        "pme_err_volume": pme_err_volume,
    }


def multiplicity_profile(volume, axis):
    """Mean of the voxel PME over the two other axes, for every slice along `axis` (0: x, 1: y, 2: z).

    A mean of voxel values: every voxel with enough ions counts the same, whatever its ion count.
    """
    other_axes = tuple(a for a in (0, 1, 2) if a != axis)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # a slice without a filled voxel: NaN
        profile = np.nanmean(volume["pme_volume"], axis=other_axes)
    return {"edges": volume[("x_edges", "y_edges", "z_edges")[axis]], "profile": profile}


def projected(x, y, z, view, theta=0.0):
    """The (horizontal, vertical) coordinates of a projection (methods, "Projections").

    Top view: (x, y), summed along z. Side view at theta degrees about z:
    u = x cos(theta) + y sin(theta) horizontally, z vertically, summed along
    w = -x sin(theta) + y cos(theta). At 0, 90 and 180 degrees u is x, y, -x exactly.
    """
    if view == "top":
        return np.asarray(x), np.asarray(y)
    exact = {0.0: lambda: np.asarray(x), 90.0: lambda: np.asarray(y), 180.0: lambda: -np.asarray(x)}
    if theta in exact:
        return exact[theta](), np.asarray(z)
    t = np.deg2rad(theta)
    return np.asarray(x, dtype=float) * np.cos(t) + np.asarray(y, dtype=float) * np.sin(t), np.asarray(z)


def multiplicity_map(x, y, z, mult, bin_size, view, theta=0.0, min_counts=1, selected=None):
    """Pooled local PME per pixel of a projection: selected ions of multiple events / selected ions,
    both summed along the direction of view (not a mean of voxel PMEs).

    The pixels are cubes' faces: edges from the smallest coordinate of all ions along each axis
    of the map (`cube_edges`), as the 3D grid has them.
    """
    selected = np.ones(len(mult), dtype=bool) if selected is None else np.asarray(selected)
    h, v = projected(x, y, z, view, theta)
    edges = [cube_edges(h, bin_size), cube_edges(v, bin_size)]
    count_map = np.histogram2d(h[selected], v[selected], bins=edges)[0]
    multi = selected & (mult > 1)
    multi_map = np.histogram2d(h[multi], v[multi], bins=edges)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        pme_map = np.where(count_map >= min_counts, multi_map / count_map, np.nan)
    return {"h_edges": edges[0], "v_edges": edges[1], "count_map": count_map, "multi_map": multi_map, "pme_map": pme_map}


def map_profile(the_map, axis, min_counts=1):
    """Pooled PME of every slice across `axis` of a map (0 horizontal, 1 vertical): its ions of
    multiple events over all its ions, NaN where the slice has fewer than `min_counts` ions.
    """
    count = the_map["count_map"].sum(axis=1 - axis)
    multi = the_map["multi_map"].sum(axis=1 - axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(count >= min_counts, multi / count, np.nan)


def profile_over_depth(z_edges, profile, z_falls_with_the_measurement=True):
    """A profile along z turned into one over depth below the top (nm, growing downward).

    Where z falls as the measurement goes on, the top is the largest z: depth = top - z, and the
    profile is reversed. Otherwise depth = z - smallest z.
    """
    if z_falls_with_the_measurement:
        return (z_edges[-1] - z_edges)[::-1], profile[::-1]
    return z_edges - z_edges[0], profile
