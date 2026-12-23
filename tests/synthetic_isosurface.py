"""Synthetic data with a known PME inside and outside a shape, for the isosurface mode (issue #109).

Events are placed uniformly in a box; an event inside the shape has two ions with probability
`p_inside`, outside with `p_outside`, else one. The local PME (fraction of ions in multiple events)
is then `2p / (1 + p)` on either side. The event density is lowered inside by `(1 + p_outside) /
(1 + p_inside)`, so the *ion* density is the same on both sides, as in a real specimen where the
atom density does not change at a boundary but the evaporation behaviour does. The ions of an event
lie around its position with a Gaussian spread of `jitter` nm per axis (the ions of a multiple
event come from neighbouring sites); the region an ion counts for is that of its event.

So the true PME profile across the surface is a step from `pme_outside` to `pme_inside`, smeared
only by `jitter` (0.3 nm): at more than about 1 nm from the surface it is the plateau of its side.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Synthetic:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    mult: np.ndarray
    event: np.ndarray
    event_position: np.ndarray
    centre: np.ndarray
    radius: float
    box: np.ndarray
    pme_inside: float
    pme_outside: float
    shape: str = "sphere"


def p_double(pme: float) -> float:
    """Probability of a two-ion event that gives the ion fraction `pme` in multiple events."""
    return pme / (2 - pme)


def _events(box, inside_of, pme_inside, pme_outside, density, seed, jitter):
    rng = np.random.default_rng(seed)
    box = np.asarray(box, dtype=np.float64)
    p_in, p_out = p_double(pme_inside), p_double(pme_outside)
    # Candidate events at the density of the outside, thinned inside to keep the ion density.
    n_candidates = rng.poisson(density * np.prod(box) / (1 + p_out))
    position = rng.uniform(0, box, (n_candidates, 3))
    inside = inside_of(position)
    keep = ~inside | (rng.random(n_candidates) < (1 + p_out) / (1 + p_in))
    position, inside = position[keep], inside[keep]
    mult_event = 1 + (rng.random(position.shape[0]) < np.where(inside, p_in, p_out))
    event = np.repeat(np.arange(position.shape[0]), mult_event)
    ions = position[event] + rng.normal(0, jitter, (event.size, 3))
    return ions.astype(np.float32), mult_event[event].astype(np.int64), event.astype(np.int64), position


def sphere(seed=0, box=(48.0, 48.0, 48.0), centre=(24.3, 23.7, 24.9), radius=12.0,
           pme_inside=0.8, pme_outside=0.4, density=20.0, jitter=0.3) -> Synthetic:  # fmt: skip
    """A sphere of higher PME in a box of `density` ions per nm^3."""
    centre = np.asarray(centre)
    ions, mult, event, position = _events(
        box, lambda p: np.linalg.norm(p - centre, axis=1) < radius, pme_inside, pme_outside, density, seed, jitter
    )
    return Synthetic(*ions.T, mult, event, position, centre, radius, np.asarray(box), pme_inside, pme_outside)


def cylinder(seed=0, box=(48.0, 48.0, 48.0), centre=(24.3, 23.7), radius=10.0,
             pme_inside=0.8, pme_outside=0.4, density=20.0, jitter=0.3) -> Synthetic:  # fmt: skip
    """A cylinder along z through the whole box: its surface is cut off at the top and bottom."""
    axis = np.asarray(centre)
    ions, mult, event, position = _events(
        box, lambda p: np.linalg.norm(p[:, :2] - axis, axis=1) < radius, pme_inside, pme_outside, density, seed, jitter
    )
    full_centre = np.array([axis[0], axis[1], box[2] / 2])
    return Synthetic(*ions.T, mult, event, position, full_centre, radius, np.asarray(box), pme_inside, pme_outside, "cylinder")


def with_species(data: Synthetic, seed=0, target_inside=0.7, target_outside=0.2, unranged=0.1) -> np.ndarray:
    """A species per ion for `data` (as `assign_species` gives it): -1 for a share `unranged` of the
    ions everywhere, else the target species 0 with probability `target_inside` for an ion whose
    event lies inside the shape and `target_outside` outside, else species 1. The concentration of
    species 0 among the ranged ions is then `target_inside` inside and `target_outside` outside."""
    rng = np.random.default_rng(seed)
    position = data.event_position[data.event]
    if data.shape == "cylinder":
        inside = np.linalg.norm(position[:, :2] - data.centre[:2], axis=1) < data.radius
    else:
        inside = np.linalg.norm(position - data.centre, axis=1) < data.radius
    species = np.where(rng.random(data.x.size) < np.where(inside, target_inside, target_outside), 0, 1)
    species[rng.random(data.x.size) < unranged] = -1
    return species.astype(np.int64)


def layered(seed=0, box=(48.0, 48.0, 48.0), z0=24.0, mirror=False, rim=0.0, pme_rim=0.3, radius=None,
            pme_low=0.4, pme_high=0.8, density=4.0, jitter=0.3) -> Synthetic:  # fmt: skip
    """A specimen with one flat boundary at `z = z0` (issue #110, #111): PME `pme_high` above it and
    `pme_low` below, or the other way round with `mirror`. With `radius` the specimen is a cylinder of
    that radius along z through the middle of the box (the voxels around it are empty, as around a real
    specimen); else it fills the box. With `rim` > 0 the events within `rim` nm of its lateral surface
    (of the cylinder, or of the box's side faces) have PME `pme_rim` instead, as the outer shell of a
    real specimen does. As in `_events`, the ion density is the same everywhere."""
    rng = np.random.default_rng(seed)
    box = np.asarray(box, dtype=np.float64)
    p_min = p_double(min(pme_low, pme_high, pme_rim if rim > 0 else 1.0))
    n_candidates = rng.poisson(density * np.prod(box) / (1 + p_min))
    position = rng.uniform(0, box, (n_candidates, 3))
    if radius is not None:
        radial = np.linalg.norm(position[:, :2] - box[:2] / 2, axis=1)
        position, radial = position[radial < radius], radial[radial < radius]
    upper = position[:, 2] > z0
    pme = np.where(upper != mirror, pme_high, pme_low)
    if rim > 0:
        if radius is not None:
            near = radial > radius - rim
        else:
            near = ((position[:, :2] < rim) | (position[:, :2] > box[:2] - rim)).any(axis=1)
        pme = np.where(near, pme_rim, pme)
    p_event = p_double(pme)
    keep = rng.random(position.shape[0]) < (1 + p_min) / (1 + p_event)
    position, p_event = position[keep], p_event[keep]
    mult_event = 1 + (rng.random(position.shape[0]) < p_event)
    event = np.repeat(np.arange(position.shape[0]), mult_event)
    ions = (position[event] + rng.normal(0, jitter, (event.size, 3))).astype(np.float32)
    mult = mult_event[event].astype(np.int64)
    event = event.astype(np.int64)
    if radius is not None:
        # one stray ion in two opposite corners of the box: the grid built around the ions then covers
        # the box, and the voxels around the cylinder are empty -- the exterior the margin is measured
        # from (the bounding box of a real specimen is larger than the specimen too)
        corners = np.array([[0.1, 0.1, 0.1], box - 0.1], dtype=np.float32)
        ions = np.concatenate([ions, corners])
        mult = np.concatenate([mult, [1, 1]])
        event = np.concatenate([event, event.max() + np.arange(1, 3)])
    centre = np.array([box[0] / 2, box[1] / 2, z0])
    return Synthetic(
        *ions.T, mult, event, position, centre, 0.0, box,
        pme_low if mirror else pme_high, pme_high if mirror else pme_low, "layer",
    )
