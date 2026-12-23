"""Synthetic data with a known PME inside and outside a shape (issue #109; not part of the app).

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
    return Synthetic(*ions.T, mult, event, position, full_centre, radius, np.asarray(box), pme_inside, pme_outside)
