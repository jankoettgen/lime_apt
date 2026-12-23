"""Projections of the reconstruction onto a plane (issues #72, #76; docs/user_guide.md#volume-3d-projections).

A projection sums every ion along a direction of view onto a plane: the top view along z (axes
x, y), the side view along w = -x sin(theta) + y cos(theta), a direction in the x-y plane at the
angle theta about the z axis (axes u = x cos(theta) + y sin(theta), z). theta = 0 deg gives the
x-z plane, 90 deg the y-z plane. In the picture u runs to the right and z upward, so the viewer
looks along +w (u x z = -w points out of the screen): at 0 deg from -y along +y, x to the right;
at 90 deg from +x along -x, y to the right. theta and theta + 180 deg are mirror images
(u -> -u), so 0 to 180 deg covers every side.

The coordinates of the axes are those of the ions, computed per block (`Projection.columns`).
For 0, 90 and 180 deg they are taken as they are -- x, y, -x -- not computed, since cos(90 deg)
is 6.1e-17 in floating point, not 0, and u would then not be bit-identical to y: a side view at
0 or 90 deg counts exactly what a 3D count summed along y or x does (on the same edges). For
every other angle u is x cos(theta) + y sin(theta) in float64 from the stored float32
coordinates; an ion whose exact u lies on a pixel edge then falls on the side the rounding of u
gives it (the edge rule itself is that of `np.histogramdd`).

`theta` is kept rounded to 1e-6 deg, so the key of a projection and what it computes agree.
Pure geometry, no counting: the counts are `lime_apt.core.histogram.count_histograms`, the grids
`lime_apt.analysis.multiplicity.projection_edges`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

TOP = "top"
SIDE = "side"
VIEWS = (TOP, SIDE)
THETA_MIN = 0.0
THETA_MAX = 180.0
_THETA_DECIMALS = 6


@dataclass(frozen=True)
class Projection:
    """A top view (`view` TOP) or a side view at `theta` degrees about z (`view` SIDE); see the
    module docstring. `theta` means nothing for a top view and is kept as 0 there."""

    view: str = TOP
    theta: float = 0.0

    def __post_init__(self) -> None:
        if self.view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}, got {self.view!r}")
        theta = round(float(self.theta), _THETA_DECIMALS) if self.view == SIDE else 0.0
        if not THETA_MIN <= theta <= THETA_MAX:
            raise ValueError(f"theta must lie between {THETA_MIN:g} and {THETA_MAX:g} degrees, got {theta!r}")
        object.__setattr__(self, "theta", theta + 0.0)  # -0.0 -> 0.0

    @property
    def key(self) -> tuple:
        """Everything that decides the projection, hashable (a cache key part)."""
        return (TOP,) if self.view == TOP else (SIDE, self.theta)

    def columns(self, x, y, z) -> Callable[[int, int], tuple[np.ndarray, np.ndarray]]:
        """`columns(start, stop)` -> (horizontal, vertical) coordinates of the ions start:stop."""
        if self.view == TOP:
            return lambda start, stop: (x[start:stop], y[start:stop])
        if self.theta == 0.0:
            return lambda start, stop: (x[start:stop], z[start:stop])
        if self.theta == 90.0:
            return lambda start, stop: (y[start:stop], z[start:stop])
        if self.theta == 180.0:
            return lambda start, stop: (-np.asarray(x[start:stop]), z[start:stop])
        radians = np.deg2rad(self.theta)
        cos, sin = np.cos(radians), np.sin(radians)

        def rotated(start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
            u = np.asarray(x[start:stop], dtype=np.float64) * cos + np.asarray(y[start:stop], dtype=np.float64) * sin
            return u, z[start:stop]

        return rotated

    def axis_names(self) -> tuple[str, str]:
        """The names of the horizontal and vertical axes: ("x", "y") for the top view; for a side
        view ("x", "z") at 0 deg, ("y", "z") at 90 deg, ("-x", "z") at 180 deg, else ("u", "z")."""
        if self.view == TOP:
            return "x", "y"
        return {0.0: "x", 90.0: "y", 180.0: "-x"}.get(self.theta, "u"), "z"

    def axis_labels(self) -> tuple[str, str]:
        """Axis titles in nm: "x (nm)", "u at θ = 37° (nm)", ..."""
        horizontal, vertical = self.axis_names()
        if horizontal == "u":
            horizontal = f"u at θ = {self.theta:g}°"
        return f"{horizontal} (nm)", f"{vertical} (nm)"

    def describe(self) -> str:
        """"top (x–y)" or "side, θ = 37°" (for export parameters and notes)."""
        return "top (x–y)" if self.view == TOP else f"side, θ = {self.theta:g}°"
