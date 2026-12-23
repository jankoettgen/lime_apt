"""Cylinder ROI of the interface analysis (issue #127): a composition profile along any direction.

The proxigram of the interface analysis bins the ions by their signed distance to a plane or a
surface the field defines. A cylinder placed by hand takes a profile along a direction the user
chooses instead: the ions inside the cylinder, binned by their position along its axis. Everything
else is the proxigram's: the quantities (local PME, or the concentration of a target species among
the ranged ions), the counts per bin and the error over events -- `multiplicity_cylinder_profile` and
`concentration_cylinder_profile` call `lime_apt.analysis.multiplicity.multiplicity_proxigram` and
`lime_apt.analysis.interface.concentration_proxigram` themselves, with the cylinder's selection as the
ion mask and the position along the axis in place of the distance to the plane. So a cylinder and a
proxigram that take the same ions into the same bins give the same numbers, bit for bit.

**Geometry.** A cylinder has a center, a unit axis, a radius and a length. The axis is given by two
angles (`axis_from_angles`): the polar angle theta against +z and the azimuth phi from +x towards +y,
in degrees. The position of a point along the axis is measured from the center, positive in the
axis' direction (`Cylinder.axial_distance`); the profile runs from -length/2 to +length/2.

**Which ions are inside (`Cylinder.contains`).** The cylinder is closed: a point counts as inside when
its distance from the axis is at most the radius and its position along the axis at most half the
length from the center -- a point on the mantle or on a cap is inside. Both are compared with a
tolerance of `BOUNDARY_TOLERANCE` (1e-9 nm), so that a point on the boundary of an oblique cylinder
does not fall out by the rounding of double precision (without it, about half the points constructed
exactly on the mantle of an oblique cylinder came out outside). The tolerance lies far below the
resolution of the coordinates, which an .epos file stores as float32 (about 1e-5 nm at 100 nm). An
ion inside the tolerance beyond a cap is binned at the cap (`Cylinder.position` clips to
+-length/2), so every ion inside is counted.

**Where the axis crosses the isosurface (`axis_crossings`).** The field of the interface analysis is
sampled trilinearly along the axis (between the voxel centers; a voxel that does not count is left
out of the average, as the volume rendering does) in steps of a fraction of a voxel, and every change
of side of the threshold between two valid samples is a crossing, placed by linear interpolation
between them. Positions along the axis, as in the profile.

No reference implementation: validated on synthetic data with a known boundary
(`tests/test_cylinder_profile.py`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from lime_apt.analysis.interface import (
    ConcentrationProxigram,
    Plane,
    concentration_proxigram,
    signed_distance_to_plane,
)
from lime_apt.analysis.multiplicity import MultiplicityProxigram, multiplicity_proxigram

# nm: a point this close to the mantle or a cap counts as on it (see the module docstring).
BOUNDARY_TOLERANCE = 1e-9
# The field is sampled along the axis in steps of this fraction of a voxel (`axis_crossings`).
CROSSING_STEPS_PER_VOXEL = 8
# Below this horizontal component the axis is along z, and the azimuth is undefined.
_POLE = 1e-12


def axis_from_angles(theta: float, phi: float) -> np.ndarray:
    """The unit vector of polar angle `theta` (degrees, against +z) and azimuth `phi` (degrees, from
    +x towards +y): `(sin theta cos phi, sin theta sin phi, cos theta)`. Exactly +z at theta 0 and
    exactly -z at theta 180, whatever phi."""
    theta = float(theta)
    t, p = math.radians(theta), math.radians(float(phi))
    if theta in (0.0, 180.0):
        return np.array([0.0, 0.0, 1.0 if theta == 0.0 else -1.0])
    return np.array([math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)])


def angles_from_axis(axis, phi_hint: float = 0.0) -> tuple[float, float]:
    """`(theta, phi)` in degrees of the direction `axis` (any length but 0): theta in [0, 180], phi in
    (-180, 180]. Along z (a pole) the azimuth is undefined: `phi_hint` is returned for it, so that a
    direction tilted to the pole and back keeps its azimuth."""
    a = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(a))
    if not norm > 0 or not math.isfinite(norm):
        raise ValueError("an axis needs a direction (a vector of finite, non-zero length)")
    a = a / norm
    horizontal = math.hypot(a[0], a[1])
    theta = math.degrees(math.atan2(horizontal, a[2]))
    if horizontal < _POLE:
        return theta, float(phi_hint)
    phi = math.degrees(math.atan2(a[1], a[0]))
    return theta, 180.0 if phi == -180.0 else phi


@dataclass(frozen=True)
class Cylinder:
    """A cylinder ROI: `center` (nm), unit `axis`, `radius` and `length` (nm, both > 0).

    `axis` is normalized on construction; `from_angles` builds one from the two angles of the view."""

    center: tuple[float, float, float]
    axis: tuple[float, float, float]
    radius: float
    length: float

    def __post_init__(self) -> None:
        center = tuple(float(c) for c in self.center)
        if len(center) != 3 or not all(math.isfinite(c) for c in center):
            raise ValueError("the center of a cylinder needs three finite coordinates")
        a = np.asarray(self.axis, dtype=np.float64)
        norm = float(np.linalg.norm(a))
        if a.shape != (3,) or not norm > 0 or not math.isfinite(norm):
            raise ValueError("the axis of a cylinder needs a direction (a vector of finite, non-zero length)")
        for name in ("radius", "length"):
            value = float(getattr(self, name))
            if not (value > 0 and math.isfinite(value)):
                raise ValueError(f"the {name} of a cylinder must be greater than 0")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "axis", tuple(float(v) for v in a / norm))

    @classmethod
    def from_angles(cls, center, radius: float, length: float, theta: float, phi: float) -> Cylinder:
        return cls(tuple(center), tuple(axis_from_angles(theta, phi)), radius, length)

    def axis_plane(self) -> Plane:
        """The plane through the center normal to the axis: the signed distance to it is the position
        along the axis (`signed_distance_to_plane`)."""
        return Plane(
            centroid=np.asarray(self.center, dtype=np.float64),
            normal=np.asarray(self.axis, dtype=np.float64),
            rms_distance=0.0,
            singular_values=np.zeros(3),
        )

    def axial_distance(self, x, y, z) -> np.ndarray:
        """Position of points along the axis, from the center, positive in the axis' direction (nm)."""
        return signed_distance_to_plane(x, y, z, self.axis_plane())

    def position(self, x, y, z) -> np.ndarray:
        """`axial_distance` clipped to the profile's range [-length/2, +length/2]: the position the
        profile bins an ion inside at (one within the tolerance beyond a cap is binned at the cap)."""
        half = self.length / 2
        return np.clip(self.axial_distance(x, y, z), -half, half)

    def contains(self, x, y, z) -> np.ndarray:
        """Whether each point lies inside the closed cylinder: at most `radius` from the axis and at most
        `length / 2` along it from the center, both within `BOUNDARY_TOLERANCE`."""
        points = np.stack(np.broadcast_arrays(np.asarray(x), np.asarray(y), np.asarray(z)), axis=-1)
        offset = points - np.asarray(self.center, dtype=np.float64)
        axis = np.asarray(self.axis, dtype=np.float64)
        along = offset @ axis
        across = offset - along[..., None] * axis
        radial_squared = np.einsum("...i,...i->...", across, across)
        return (np.abs(along) <= self.length / 2 + BOUNDARY_TOLERANCE) & (
            radial_squared <= (self.radius + BOUNDARY_TOLERANCE) ** 2
        )

    def profile_edges(self, bin_width: float) -> np.ndarray:
        """Bin edges of `bin_width` from -length/2, the last edge at +length/2 exactly: a length that is
        not a whole number of bins gives a narrower last bin (rounding of less than 1e-9 bins is not
        counted as one)."""
        bin_width = float(bin_width)
        if not (bin_width > 0 and math.isfinite(bin_width)):
            raise ValueError("the bin width must be greater than 0")
        n_bins = max(math.ceil(self.length / bin_width - 1e-9), 1)
        edges = -self.length / 2 + np.arange(n_bins + 1) * bin_width
        edges[-1] = self.length / 2
        return edges

    def points_at(self, positions) -> np.ndarray:
        """The points `(n, 3)` of the axis at `positions` (nm from the center)."""
        t = np.asarray(positions, dtype=np.float64).reshape(-1)
        return np.asarray(self.center, dtype=np.float64) + t[:, None] * np.asarray(self.axis, dtype=np.float64)


def multiplicity_cylinder_profile(
    x, y, z, mult, cylinder: Cylinder, bin_width: float, *, event, cancel=None
) -> MultiplicityProxigram:
    """The local PME of the ions inside `cylinder` over their position along its axis, in bins of
    `bin_width` (`Cylinder.profile_edges`): `multiplicity_proxigram` with the cylinder as the ion mask
    and the position along the axis as the distance -- the same counts and error over events."""
    return multiplicity_proxigram(
        x, y, z, mult, None, bins=cylinder.profile_edges(bin_width), event=event, cancel=cancel,
        ion_mask=cylinder.contains, position=cylinder.position,
    )  # fmt: skip


def concentration_cylinder_profile(
    x, y, z, species_index, target_species, cylinder: Cylinder, bin_width: float, *, event, cancel=None
) -> ConcentrationProxigram:
    """The concentration of `target_species` among the ranged ions inside `cylinder` over their
    position along its axis: `concentration_proxigram` with the cylinder as the ion mask, as
    `multiplicity_cylinder_profile`."""
    return concentration_proxigram(
        x, y, z, species_index, target_species, None, bins=cylinder.profile_edges(bin_width), event=event,
        cancel=cancel, ion_mask=cylinder.contains, position=cylinder.position,
    )  # fmt: skip


_CORNERS = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]


def _sample(field: np.ndarray, index: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trilinear samples of `field` at index coordinates `index` `(3, m)` (0 the first voxel center):
    `(values, valid, corner)`. A NaN voxel is left out of the average and the weights of the others
    are renormalized (as the volume rendering interpolates, `_gl_volume_common`): one voxel below the
    minimum occupancy beside the boundary does not hide the crossing, and the region that does not
    count is not taken as a value of 0. A point outside the voxel centers, or whose eight voxels are
    all NaN, is invalid (NaN). `corner` `(3, m)` is the lowest of its eight voxels."""
    shape = np.asarray(field.shape)
    upper = (shape - 1)[:, None]
    inside = ((index >= 0) & (index <= upper)).all(axis=0)
    corner = np.clip(np.floor(index), 0, np.maximum(shape - 2, 0)[:, None]).astype(np.int64)
    fraction = index - corner
    total = np.zeros(index.shape[1])
    weights = np.zeros(index.shape[1])
    for i, j, k in _CORNERS:
        offset = np.array([i, j, k])[:, None]
        at = np.minimum(corner + offset, upper)
        v = field[tuple(at)]
        weight = np.prod(np.where(offset == 1, fraction, 1.0 - fraction), axis=0)
        finite = np.isfinite(v)
        total += np.where(finite, v, 0.0) * weight
        weights += np.where(finite, weight, 0.0)
    valid = inside & (weights > 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        values = np.where(valid, total / weights, np.nan)
    return values, valid, corner


def axis_crossings(
    field: np.ndarray,
    edges,
    level: float,
    cylinder: Cylinder,
    *,
    labels: np.ndarray | None = None,
    steps_per_voxel: int = CROSSING_STEPS_PER_VOXEL,
) -> np.ndarray:
    """Positions along the axis of `cylinder` (nm from its center, increasing, within +-length/2) where
    the field crosses `level` -- where the axis passes through the isosurface.

    `field` is a field of the interface analysis on the grid of bin `edges` (x, y, z; cubic voxels),
    NaN where a voxel does not count. It is sampled trilinearly along the axis every
    `1 / steps_per_voxel` voxel; a crossing lies between two valid samples on different sides of
    `level` (at or above it, below it) and is placed by linear interpolation between them. NaN voxels
    are left out of the interpolation (`_sample`); a sample outside the voxel centers, or with only NaN
    voxels around it, is invalid: no crossing is found across it. With
    `labels` (the features of the isosurface mode, 0 for no feature, e.g. one below the minimum size) a
    crossing counts only if a voxel next to one of its two samples belongs to a feature, i.e. only where
    the axis passes through a surface that is drawn. An empty array when there is none."""
    field = np.asarray(field, dtype=np.float64)
    edges = [np.asarray(e, dtype=np.float64) for e in edges]
    if field.ndim != 3 or min(field.shape) < 2:
        return np.zeros(0)
    voxel = float(edges[0][1] - edges[0][0])
    step = voxel / max(int(steps_per_voxel), 1)
    n = max(math.ceil(cylinder.length / step), 1)
    t = np.linspace(-cylinder.length / 2, cylinder.length / 2, n + 1)
    points = cylinder.points_at(t)
    index = np.stack([(points[:, a] - edges[a][0]) / voxel - 0.5 for a in range(3)])
    values, valid, corner = _sample(field, index)
    with np.errstate(invalid="ignore"):
        above = values >= level
    change = valid[:-1] & valid[1:] & (above[:-1] != above[1:])
    if labels is not None and change.any():
        labels = np.asarray(labels)
        upper = (np.asarray(labels.shape) - 1)[:, None]
        labelled = np.zeros(t.size, bool)
        for i, j, k in _CORNERS:
            at = np.minimum(corner + np.array([i, j, k])[:, None], upper)
            labelled |= labels[tuple(at)] > 0
        change &= labelled[:-1] | labelled[1:]
    k = np.flatnonzero(change)
    f0, f1 = values[k], values[k + 1]
    return t[k] + (level - f0) / (f1 - f0) * (t[k + 1] - t[k])
