"""Synthetic datasets for the search for decay tracks with an unranged fragment (issue #94), the
study's generator (not published; itself after `synthetic_dissociation`):
peaks of ions (single-isotope elements, or with `isotopes` every atom's isotope drawn from the
natural abundances), each Gaussian with relative width F, on a flat background; events of 1 to 3
ions drawn independently from that spectrum; on top, decay doubles of given channels with alpha
uniform in [0, 1], both fragments with the same relative width. Which peaks are in the range file
is chosen separately (`ranges_of`)."""

from __future__ import annotations

import numpy as np

from lime_apt.analysis.decay_tracks import apparent_mass_to_charge
from lime_apt.io.isotopes import natural_isotopes
from lime_apt.io.rrng import RrngData

FWHM_TO_SIGMA = 1 / (2 * np.sqrt(2 * np.log(2)))
MONO = ("F", "Na", "Al", "P", "Sc", "Mn", "Co", "As", "Y", "Nb", "Rh", "I", "Cs", "Pr", "Tb", "Ho", "Tm", "Au", "Bi")


def mass(el: str) -> float:
    isos = natural_isotopes()[el]
    if len(isos) != 1 and el in MONO:
        isos = sorted(isos, key=lambda i: -i.abundance)
    return isos[0].mass


def comp_mass(comp) -> float:
    return sum(n * mass(e) for e, n in comp)


def ranges_of(peaks, F: float, half_width: float = 3.0, isotopes: bool = False) -> RrngData:
    """Range file of `peaks`: list of (composition, charge), each +-`half_width` sigma; with
    `isotopes` one range per isotopologue line (>= 1 % of the largest, from the natural isotopes)."""
    sigma = F * FWHM_TO_SIGMA
    if isotopes:
        from lime_apt.analysis.decay_tracks import isotopologue_masses

        rows = sorted(((comp, q, m / q) for comp, q in peaks for m, _ in isotopologue_masses(tuple(comp))), key=lambda r: r[2])
    else:
        rows = sorted(((comp, q, comp_mass(comp) / q) for comp, q in peaks), key=lambda r: r[2])
    names = []
    for comp, _, _ in rows:
        name = "".join(f"{e}{n if n > 1 else ''}" for e, n in comp)
        if name not in names:
            names.append(name)
    return RrngData(
        species_names=names,
        species_colors=[None] * len(names),
        species_composition=[next(tuple(c) for c, _, _ in rows if "".join(f"{e}{n if n > 1 else ''}" for e, n in c) == nm) for nm in names],
        n_atoms=np.array([sum(n for _, n in next(c for c, _, _ in rows if "".join(f"{e}{k if k > 1 else ''}" for e, k in c) == nm)) for nm in names], dtype=np.int64),
        range_lower=np.array([m * (1 - half_width * sigma) for _, _, m in rows]),
        range_upper=np.array([m * (1 + half_width * sigma) for _, _, m in rows]),
        range_species=np.array([names.index("".join(f"{e}{n if n > 1 else ''}" for e, n in c)) for c, _, _ in rows], dtype=np.int64),
        overlaps=[],
    )  # fmt: skip


def sample_mass(comp, size: int, rng, isotopes: bool) -> np.ndarray:
    """Masses of `size` ions of `comp`: the most abundant isotope of each element, or with
    `isotopes` every atom's isotope drawn from the natural abundances."""
    if not isotopes:
        return np.full(size, comp_mass(comp))
    table = natural_isotopes()
    out = np.zeros(size)
    for el, count in comp:
        masses = np.array([i.mass for i in table[el]])
        p = np.array([i.abundance for i in table[el]])
        out += masses[rng.choice(masses.size, size=(size, count), p=p / p.sum())].sum(axis=1)
    return out


def dataset(n_events, peaks, weights, channels, seed, F=4e-3, background=0.15, bg_range=(20.0, 130.0),
            probabilities=(0.5, 0.35, 0.15), isotopes: bool = False):  # fmt: skip
    """`(m_n, mult, event)`. `peaks`: (composition, charge); `weights`: their shares; `channels`:
    list of ((comp_a, q_a), (comp_b, q_b), n_decays). `isotopes`: isotopes drawn atom by atom
    (`sample_mass`), else every element has its most abundant isotope."""
    rng = np.random.default_rng(seed)
    sigma = F * FWHM_TO_SIGMA
    weights = np.asarray(weights, float) / np.sum(weights)
    sizes = rng.choice((1, 2, 3), size=n_events, p=probabilities)
    n = int(sizes.sum())
    which = rng.choice(len(peaks), size=n, p=weights)
    m_n = np.zeros(n)
    for k, (c, q) in enumerate(peaks):
        sel = which == k
        m_n[sel] = sample_mass(c, int(sel.sum()), rng, isotopes) / q
    m_n = m_n * (1 + sigma * rng.standard_normal(n))
    flat = rng.random(n) < background
    m_n[flat] = rng.uniform(*bg_range, int(flat.sum()))
    events = np.split(m_n, np.cumsum(sizes)[:-1])
    extra = []
    for (ca, qa), (cb, qb), count in channels:
        if not count:
            continue
        a = rng.random(count)
        x, y = apparent_mass_to_charge(sample_mass(ca, count, rng, isotopes), qa, sample_mass(cb, count, rng, isotopes), qb, a)
        x = x * (1 + sigma * rng.standard_normal(count))
        y = y * (1 + sigma * rng.standard_normal(count))
        extra += [np.array([p, q]) for p, q in zip(x, y, strict=True)]
    positions = rng.integers(0, len(events) + 1, len(extra))
    order = np.argsort(positions, kind="stable")
    out, last = [], 0
    for k in order:  # insert without the quadratic list.insert
        out.extend(events[last : positions[k]])
        out.append(rng.permutation(extra[k]))
        last = positions[k]
    out.extend(events[last:])
    sizes = np.array([e.size for e in out])
    m_n = np.concatenate(out).astype(np.float32)
    event = np.repeat(np.arange(sizes.size), sizes)
    return m_n, np.repeat(sizes, sizes), event


def true_line(ca, qa, cb, qb):
    """(p, mu) of a channel in the folded orientation (fragment of lower m/q first)."""
    ma, mb = comp_mass(ca), comp_mass(cb)
    if ma / qa > mb / qb:
        ma, mb, qa, qb = mb, ma, qb, qa
    return (qa + qb) / (ma + mb), ma / (ma + mb)


# The base case of the issue: CoNb 2+ -> Co+ + Nb+, with Co+ ranged and Nb+ (and the parent) not.
CO, NB, AL = (("Co", 1),), (("Nb", 1),), (("Al", 1),)
CONB = (("Co", 1), ("Nb", 1))
BASE_PEAKS = [(AL, 1), (CO, 1), (NB, 1), (CONB, 2)]
BASE_WEIGHTS = [0.2, 0.35, 0.3, 0.15]
BASE_RANGED = [(AL, 1), (CO, 1)]
BASE_CHANNEL = ((CO, 1), (NB, 1))
