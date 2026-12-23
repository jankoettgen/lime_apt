"""Synthetic datasets with in-flight dissociation of a known size (issue #26).

Peaks of Al+, Co+, Nb+ and CoNb 2+ (Al, Co and Nb have a single isotope, so every channel has one
track), each Gaussian with a relative width `rel_fwhm`, on a flat background; events of 1 to 3
ions drawn independently from that spectrum. On top, `decays` double events in which CoNb 2+
splits into Co+ + Nb+ at alpha uniform in [0, 1] (or with `alpha` given), both fragments with the
same relative peak width -- a channel of known size on its decay track.
"""

from __future__ import annotations

import numpy as np

from lime_apt.analysis.decay_tracks import apparent_mass_to_charge
from lime_apt.io.isotopes import natural_isotopes
from lime_apt.io.rrng import RrngData

FWHM_TO_SIGMA = 1 / (2 * np.sqrt(2 * np.log(2)))


def masses() -> dict[str, float]:
    table = natural_isotopes()
    return {el: table[el][0].mass for el in ("Al", "Co", "Nb")}


def ranges(rel_fwhm: float = 4e-3, half_width: float = 3.0, with_parent: bool = True) -> RrngData:
    """Al+, Co+, Nb+ and CoNb 2+ (left out with `with_parent` False: the decays' parent is then not
    in the range file), each range +-`half_width` sigma of its peak."""
    m = masses()
    peaks = [("Al", (("Al", 1),), m["Al"]), ("Co", (("Co", 1),), m["Co"]),
             ("CoNb", (("Co", 1), ("Nb", 1)), (m["Co"] + m["Nb"]) / 2), ("Nb", (("Nb", 1),), m["Nb"])]  # fmt: skip
    if not with_parent:
        peaks = [p for p in peaks if p[0] != "CoNb"]
    peaks.sort(key=lambda p: p[2])
    sigma = rel_fwhm * FWHM_TO_SIGMA
    names = [p[0] for p in peaks]
    return RrngData(
        species_names=names,
        species_colors=[None] * len(names),
        species_composition=[p[1] for p in peaks],
        n_atoms=np.array([sum(c for _, c in p[1]) for p in peaks], dtype=np.int64),
        range_lower=np.array([p[2] * (1 - half_width * sigma) for p in peaks]),
        range_upper=np.array([p[2] * (1 + half_width * sigma) for p in peaks]),
        range_species=np.arange(len(peaks), dtype=np.int64),
        overlaps=[],
    )


def dataset(n_events: int, decays: int, seed: int, rel_fwhm: float = 4e-3, background: float = 0.15,
            multiplicities=(1, 2, 3), probabilities=(0.5, 0.35, 0.15), alpha=None, correlated_tails: int = 0,
            with_decays: bool = False):  # fmt: skip
    """`(m_n, mult, event)` per ion (float32, int, int) for `n_events` events plus `decays` decay
    doubles (inserted at random places in the event sequence). `correlated_tails` adds as many
    double events of Co+ + Nb+ that both lie late by the same relative amount (a shared energy
    deficit, exponential with mean 3 FWHM): a correlation off the peaks that is not a decay.
    `with_decays` also returns the (m/n, m/n) of the decay pairs as a fourth array, shape (decays, 2)."""
    rng = np.random.default_rng(seed)
    m = masses()
    peak = np.array([m["Al"], m["Co"], m["Nb"], (m["Co"] + m["Nb"]) / 2])
    weight = np.array([0.2, 0.35, 0.3, 0.15])
    sigma = rel_fwhm * FWHM_TO_SIGMA
    sizes = rng.choice(multiplicities, size=n_events, p=probabilities)
    n = int(sizes.sum())
    which = rng.choice(peak.size, size=n, p=weight)
    m_n = peak[which] * (1 + sigma * rng.standard_normal(n))
    flat = rng.random(n) < background
    m_n[flat] = rng.uniform(20.0, 120.0, int(flat.sum()))
    events = np.split(m_n, np.cumsum(sizes)[:-1])
    extra = []
    decay_xy = np.empty((0, 2))
    if decays:
        a = rng.random(decays) if alpha is None else np.full(decays, float(alpha))
        x, y = apparent_mass_to_charge(m["Co"], 1, m["Nb"], 1, a)
        x = x * (1 + sigma * rng.standard_normal(decays))
        y = y * (1 + sigma * rng.standard_normal(decays))
        extra += [np.array([p, q]) for p, q in zip(x, y)]
        decay_xy = np.column_stack([x, y]).astype(np.float32).astype(np.float64)
    if correlated_tails:
        shift = 1 + rng.exponential(3 * rel_fwhm, correlated_tails)
        x = m["Co"] * shift * (1 + sigma * rng.standard_normal(correlated_tails))
        y = m["Nb"] * shift * (1 + sigma * rng.standard_normal(correlated_tails))
        extra += [np.array([p, q]) for p, q in zip(x, y)]
    for ev in extra:
        events.insert(int(rng.integers(0, len(events) + 1)), rng.permutation(ev))
    sizes = np.array([e.size for e in events])
    m_n = np.concatenate(events).astype(np.float32)
    event = np.repeat(np.arange(sizes.size), sizes)
    if with_decays:
        return m_n, np.repeat(sizes, sizes), event, decay_xy
    return m_n, np.repeat(sizes, sizes), event


# --- the scenes of the sector study (issue #95, its script 24; not published) ----------------------
#
# The same spectrum, with true events of 1 to 5 independent ions, and decays of CoNb 2+ -> Co+ + Nb+
# at alpha uniform in 0.05 ... 0.95 in events of known observed multiplicity. `sector_scene` is the
# study's `build`, draw for draw, so its seeds give the study's datasets.

SCENE_FWHM = 4e-3
SCENE_EVENTS = 400_000
SCENE_MULTIPLICITIES, SCENE_PROBABILITIES = (1, 2, 3, 4, 5), (0.45, 0.25, 0.15, 0.10, 0.05)
SCENE_BACKGROUND = 0.15
SCENE_SEED_BASE = 1000
SCENE_REFERENCE_SEED = 12345


def _scene_peaks() -> np.ndarray:
    m = masses()
    return np.array([m["Al"], m["Co"], m["Nb"], (m["Co"] + m["Nb"]) / 2])


def _scene_spectrum(rng, n):
    sigma = SCENE_FWHM * FWHM_TO_SIGMA
    m = _scene_peaks()[rng.choice(4, size=n, p=np.array([0.2, 0.35, 0.3, 0.15]))] * (1 + sigma * rng.standard_normal(n))
    flat = rng.random(n) < SCENE_BACKGROUND
    m[flat] = rng.uniform(20.0, 120.0, int(flat.sum()))
    return m


def scene_fragments(rng, n):
    """m/n of both fragments of `n` decays CoNb 2+ -> Co+ + Nb+, alpha uniform in 0.05 ... 0.95."""
    sigma = SCENE_FWHM * FWHM_TO_SIGMA
    m = masses()
    x, y = apparent_mass_to_charge(m["Co"], 1, m["Nb"], 1, rng.uniform(0.05, 0.95, n))
    return x * (1 + sigma * rng.standard_normal(n)), y * (1 + sigma * rng.standard_normal(n))


def _scene_late_pair(rng, n):
    sigma = SCENE_FWHM * FWHM_TO_SIGMA
    m = masses()
    shift = 1 + rng.exponential(3 * SCENE_FWHM, n)
    return m["Co"] * shift * (1 + sigma * rng.standard_normal(n)), m["Nb"] * shift * (1 + sigma * rng.standard_normal(n))


def sector_scene(seed: int, scenario: str):
    """`(m_n, mult, event, truth)` of one scene: "i" one decay per event in 3000 events each of
    observed multiplicity 2 ... 6; "ii" no decays; "iii" no decays, but 3000 pairs Co+ + Nb+ per
    multiplicity 2 ... 6 that are late together; "iv-a" every true ion decays with probability
    0.04; "iv-b" two decays always together, in 3000 events each of multiplicity 4, 5, 6. `truth`:
    the decays per observed multiplicity (index m) and the ions and multi-hit ions of the true
    events."""
    rng = np.random.default_rng(seed)
    sizes = rng.choice(SCENE_MULTIPLICITIES, size=SCENE_EVENTS, p=SCENE_PROBABILITIES)
    events = np.split(_scene_spectrum(rng, int(sizes.sum())), np.cumsum(sizes)[:-1])
    true_sizes = list(sizes)
    decays = np.zeros(20, np.int64)
    extra, extra_true = [], []
    if scenario in ("i", "iii"):
        for m in range(2, 7):
            n = 3000
            pair = scene_fragments(rng, n) if scenario == "i" else _scene_late_pair(rng, n)
            others = _scene_spectrum(rng, n * (m - 2)).reshape(n, m - 2)
            extra += [np.r_[pair[0][k], pair[1][k], others[k]] for k in range(n)]
            extra_true += [m - 1 if scenario == "i" else m] * n
            if scenario == "i":
                decays[m] += n
    if scenario == "iv-b":
        for m in (4, 5, 6):
            n = 3000
            a, b = scene_fragments(rng, n), scene_fragments(rng, n)
            others = _scene_spectrum(rng, n * (m - 4)).reshape(n, m - 4)
            extra += [np.r_[a[0][k], a[1][k], b[0][k], b[1][k], others[k]] for k in range(n)]
            extra_true += [m - 2] * n
            decays[m] += 2 * n
    if scenario == "iv-a":
        p = 0.04
        for e in range(len(events)):
            hit = np.flatnonzero(rng.random(events[e].size) < p)
            if hit.size:
                fx, fy = scene_fragments(rng, hit.size)
                events[e] = np.r_[np.delete(events[e], hit), fx, fy]
                decays[events[e].size] += hit.size
    for ev, t in zip(extra, extra_true, strict=True):
        at = int(rng.integers(0, len(events) + 1))
        events.insert(at, ev)
        true_sizes.insert(at, t)
    events = [rng.permutation(e) for e in events]
    obs = np.array([e.size for e in events])
    true_sizes = np.array(true_sizes)
    truth = {"decays": decays, "ions": int(true_sizes.sum()), "multi": int(true_sizes[true_sizes > 1].sum())}
    return np.concatenate(events).astype(np.float32), np.repeat(obs, obs), np.repeat(np.arange(obs.size), obs), truth


# --- many channels at once (issue #101) -----------------------------------------------------------
#
# Seven elements with a single isotope, each as a 1+ peak; every pair of two of them makes a parent
# (AB) 2+ that is not in the range file, i.e. a candidate of stage A (21 of them). `MANY_DECAYING` of
# those decay in double events on their tracks: more than the 15 the search used to count exactly.

MANY_ELEMENTS = ("Na", "Al", "Sc", "Co", "As", "Nb", "I")
MANY_FWHM = 2e-3


def _many_pairs() -> list[tuple[str, str]]:
    els = MANY_ELEMENTS
    return [(els[a], els[b]) for a in range(len(els)) for b in range(a + 1, len(els))]


# every pair but three (one of each of the lightest, a middle and the heaviest element)
MANY_DECAYING = tuple(p for p in _many_pairs() if p not in (("Na", "Al"), ("Sc", "As"), ("Nb", "I")))


def many_ranges(rel_fwhm: float = MANY_FWHM, half_width: float = 3.0) -> RrngData:
    """The seven elements of `MANY_ELEMENTS` at 1+, each range +-`half_width` sigma of its peak."""
    table = natural_isotopes()
    peaks = sorted((table[el][0].mass, el) for el in MANY_ELEMENTS)
    sigma = rel_fwhm * FWHM_TO_SIGMA
    names = [el for _, el in peaks]
    mass = np.array([m for m, _ in peaks])
    return RrngData(
        species_names=names,
        species_colors=[None] * len(names),
        species_composition=[((el, 1),) for el in names],
        n_atoms=np.ones(len(names), dtype=np.int64),
        range_lower=mass * (1 - half_width * sigma),
        range_upper=mass * (1 + half_width * sigma),
        range_species=np.arange(len(names), dtype=np.int64),
        overlaps=[],
    )


def many_dataset(n_events: int, decays_per_channel: int, seed: int, rel_fwhm: float = MANY_FWHM,
                 decaying=MANY_DECAYING, background: float = 0.15):  # fmt: skip
    """`(m_n, mult, event)` of `n_events` events of 1 to 3 ions drawn independently from the seven
    peaks (equal weights) on a flat background, plus `decays_per_channel` double events of each
    channel (A B) 2+ -> A+ + B+ in `decaying`, alpha uniform in [0, 1], inserted at random places."""
    rng = np.random.default_rng(seed)
    table = natural_isotopes()
    peak = np.array([table[el][0].mass for el in MANY_ELEMENTS])
    sigma = rel_fwhm * FWHM_TO_SIGMA
    sizes = rng.choice((1, 2, 3), size=n_events, p=(0.5, 0.35, 0.15))
    n = int(sizes.sum())
    m_n = peak[rng.integers(0, peak.size, n)] * (1 + sigma * rng.standard_normal(n))
    flat = rng.random(n) < background
    m_n[flat] = rng.uniform(15.0, 140.0, int(flat.sum()))
    events = np.split(m_n, np.cumsum(sizes)[:-1])
    extra = []
    for a, b in decaying:
        ma, mb = table[a][0].mass, table[b][0].mass
        x, y = apparent_mass_to_charge(ma, 1, mb, 1, rng.random(decays_per_channel))
        x = x * (1 + sigma * rng.standard_normal(decays_per_channel))
        y = y * (1 + sigma * rng.standard_normal(decays_per_channel))
        extra += [np.array([p, q]) for p, q in zip(x, y)]
    for ev in extra:
        events.insert(int(rng.integers(0, len(events) + 1)), rng.permutation(ev))
    sizes = np.array([e.size for e in events])
    return np.concatenate(events).astype(np.float32), np.repeat(sizes, sizes), np.repeat(np.arange(sizes.size), sizes)
