"""The synthetic dataset of the user guide's pictures (issue #118, `packaging/guide_screenshots.py`).

No measurement enters the guide: every picture is taken of a dataset written here, from the
generators in this folder (`tests/synthetic_dissociation.py`: peaks of Al+, Co+, Nb+ and CoNb 2+ on a
flat background, and decays CoNb 2+ -> Co+ + Nb+ on their track). What this module adds is what a
picture needs and a test does not: a multiplicity distribution that looks like a measured one (true
event sizes 1 + Poisson, binomially thinned with a detection efficiency), coordinates of a tip, and
the two files (.epos, .rrng) the program loads.

    write_dataset(folder) -> (epos_path, rrng_path)
    write_dataset(folder, dead_time=True)   # the variant for the Dead time tab, see below
    write_dataset(folder, succession=True)  # the variant for the Succession tab, see below

`dead_time=True` writes `NAME_DEAD_TIME`, the same dataset with what the Dead time tab shows: the
hits of an event land around a common point of the detector (spread `HIT_SPREAD_MM`), and a detector
with a dead time that falls with the distance of two hits (`dead_time_window`: `DEAD_TIME_NS` at
distance 0, linearly down to 0 at `DEAD_TIME_REACH_MM`, the wedge of a delay-line detector) loses a
hit that arrives within that time after a hit it registered. The lost hits are taken out of their
events, so the multiplicity distribution of this variant is no longer the one drawn: the pictures
of the Multiplicity tab use the dataset without it.

`succession=True` writes `NAME_SUCCESSION`, the standard dataset with a succession built in: of the
pairs of consecutive single events whose first ion is Al, a share `FOLLOW_PROBABILITY` gets as the
second ion a Co ion (m/n and time of flight of a Co ion of the dataset) in the very next pulse
(`pslep` 1) and within `FOLLOW_SPREAD_MM` of the Al ion on the detector. Co after Al is then more
frequent, sooner and closer than chance, Al after Co is not: the Succession tab shows a cell that
stands out and a direction difference. Nothing else changes; the multiplicity distribution is the
standard one.

`write_structured_dataset(folder)` writes `NAME_STRUCTURE`, a dataset of its own for the tabs Field,
Interface and 3D volume, which need what the standard dataset does not have: structure in space and
two charge states of one element. A block of `STRUCTURE_BOX` nm has a flat boundary at
`BOUNDARY_Z`: below it the share of Co among the ranged ions is `CO_BELOW` and the local PME
`PME_BELOW`, above it `CO_ABOVE` and `PME_ABOVE` (the rest of the ranged ions is Al). Two spheres
(`STRUCTURE_SPHERES`) have the local PME `PME_INSIDE` and the Co share of their surroundings. The PME
comes from events of one or two ions, as in `tests/synthetic_isosurface.py`, with the ion density the
same everywhere. So the Interface tab finds the boundary as a plane of the Co concentration, with a
step of the PME across it, and the spheres as features of the PME. An Al ion is Al2+
instead of Al+ with a probability that falls from the middle of the detector to its rim and rises with
the depth (`al_high_share`), so the field is higher in the middle and later in the measurement. The
events are written in the order of falling z (the first ions at the top, as in a reconstruction), and
a share `STRUCTURE_BACKGROUND` of the ions lies on a flat background, unranged.

`write_structured_dataset(folder, measurement=k)` writes measurement k of a series for the meta
analysis (`NAME_SERIES`): the same block at `SERIES_DENSITY` (smaller files), another seed, and from
one measurement to the next a share of Al2+ smaller by `SERIES_FIELD_STEP` and a local PME smaller by
`SERIES_PME_STEP` (relative), as a series of rising laser pulse energy might show.

The numbers are fixed by the seed; the picture of a view is the same on every run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parent))

import synthetic_dissociation as sd
from synthetic import EPOS_DTYPE

NAME = "synthetic_AlCoNb"
EVENTS = 300_000
DECAYS = 6_000
SEED = 118
# True multiplicity 1 + Poisson(LAMBDA), up to N_TRUE; observed with efficiency EFFICIENCY.
LAMBDA = 0.9
N_TRUE = 14
EFFICIENCY = 0.80
# The variant with a dead time (`write_dataset(..., dead_time=True)`).
NAME_DEAD_TIME = NAME + "_deadtime"
HIT_SPREAD_MM = 4.0
DEAD_TIME_NS = 4.0
DEAD_TIME_REACH_MM = 8.0
# The variant with a succession (`write_dataset(..., succession=True)`).
NAME_SUCCESSION = NAME + "_succession"
FOLLOW_PROBABILITY = 0.3
FOLLOW_SPREAD_MM = 1.0
# The dataset with structure (`write_structured_dataset`).
NAME_STRUCTURE = NAME + "_structure"
STRUCTURE_BOX = (60.0, 60.0, 90.0)  # nm
STRUCTURE_SPHERES = (((22.0, 30.0, 58.0), 11.0), ((40.0, 33.0, 28.0), 8.0))  # centre (nm), radius (nm)
STRUCTURE_DENSITY = 6.0  # ions per nm³
STRUCTURE_SEED = SEED + 10
BOUNDARY_Z = 40.0  # nm
PME_INSIDE, PME_ABOVE, PME_BELOW = 0.6, 0.3, 0.2
CO_ABOVE, CO_BELOW = 0.15, 0.45
STRUCTURE_BACKGROUND = 0.05
STRUCTURE_REL_FWHM = 4e-3
DETECTOR_MM_PER_NM = 0.8  # detector x, y from the reconstructed x, y around the middle of the block
# The series of the meta analysis (`write_structured_dataset(..., measurement=k)`).
NAME_SERIES = NAME + "_series"
SERIES_DENSITY = 1.5
SERIES_FIELD_STEP = 0.15
SERIES_PME_STEP = 0.08
AL_MASS, CO_MASS = 26.9815, 58.9332


def observed_probabilities() -> tuple[np.ndarray, np.ndarray]:
    """Observed multiplicities 1..N_TRUE and their probabilities: 1 + Poisson(LAMBDA) thinned
    binomially with EFFICIENCY, events with no ion left dropped."""
    n = np.arange(1, N_TRUE + 1)
    true = np.exp((n - 1) * np.log(LAMBDA) - LAMBDA - gammaln(n))
    true /= true.sum()
    k = n[:, None]
    binom = np.exp(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)) * EFFICIENCY**k * (1 - EFFICIENCY) ** (n - k)
    binom[k > n] = 0.0
    observed = binom @ true
    return n, observed / observed.sum()


def _rrng_text(ranges) -> str:
    """The range file of `ranges` (`RrngData`) in the .rrng format."""
    elements = sorted({el for comp in ranges.species_composition for el, _ in comp})
    lines = ["[Ions]", f"Number={len(elements)}", *(f"Ion{i + 1}={el}" for i, el in enumerate(elements))]
    lines += ["[Ranges]", f"Number={ranges.range_lower.size}"]
    colors = ["33A02C", "1F78B4", "E31A1C", "FF7F00", "6A3D9A"]
    for i, (lo, hi, s) in enumerate(zip(ranges.range_lower, ranges.range_upper, ranges.range_species, strict=True)):
        comp = " ".join(f"{el}:{count}" for el, count in ranges.species_composition[s])
        lines.append(f"Range{i + 1}={lo:.4f} {hi:.4f} Vol:0.01600 {comp} Color:{colors[s % len(colors)]}")
    return "\n".join(lines) + "\n"


def dead_time_window(distance_mm: np.ndarray) -> np.ndarray:
    """The dead time (ns) after a registered hit for a second hit `distance_mm` away."""
    return DEAD_TIME_NS * np.clip(1.0 - np.asarray(distance_mm) / DEAD_TIME_REACH_MM, 0.0, None)


def _with_dead_time(records: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """`records` with the hits of an event around a common point and the hits a dead time loses
    taken out; the ions of an event in the order of their time of flight, as an instrument writes
    them. `ipp` and `pslep` are set again on the first ion of every event."""
    rng = np.random.default_rng(SEED + 2)
    n = records.size
    event = np.repeat(np.arange(sizes.size), sizes)
    pslep = records["pslep"][records["ipp"] > 0].copy()  # one per event
    center_radius = 30.0 * np.sqrt(rng.random(sizes.size))
    center_angle = rng.uniform(0.0, 2 * np.pi, sizes.size)
    records["det_x"] = (center_radius * np.cos(center_angle))[event] + rng.normal(0.0, HIT_SPREAD_MM, n)
    records["det_y"] = (center_radius * np.sin(center_angle))[event] + rng.normal(0.0, HIT_SPREAD_MM, n)
    records = records[np.lexsort((records["tof"], event))]  # events stay in their order
    position = np.arange(n) - np.repeat(np.r_[0, np.cumsum(sizes)[:-1]], sizes)
    kept = np.ones(n, dtype=bool)
    for k in range(1, int(sizes.max())):
        at_k = np.flatnonzero(position == k)
        for back in range(1, k + 1):
            earlier = at_k - back
            distance = np.hypot(records["det_x"][at_k] - records["det_x"][earlier],
                                records["det_y"][at_k] - records["det_y"][earlier])  # fmt: skip
            late = records["tof"][at_k] - records["tof"][earlier]
            lost = kept[earlier] & (late < dead_time_window(distance))
            kept[at_k[lost]] = False
    records, event = records[kept], event[kept]
    first = np.r_[True, event[1:] != event[:-1]]
    records["ipp"] = 0
    records["pslep"] = 0
    records["ipp"][first] = np.bincount(event, minlength=sizes.size)
    records["pslep"][first] = pslep
    return records


def species_of(m_n: np.ndarray) -> np.ndarray:
    """The species (index into the range file's names) of every m/n, -1 outside every range."""
    ranges = sd.ranges()
    species = np.full(np.shape(m_n), -1, dtype=np.int64)
    for lower, upper, s in zip(ranges.range_lower, ranges.range_upper, ranges.range_species, strict=True):
        species[(m_n >= lower) & (m_n <= upper)] = s
    return species


def _with_succession(records: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """`records` with Co built in after a share of the single Al events (module docstring)."""
    rng = np.random.default_rng(SEED + 3)
    names = sd.ranges().species_names
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    single = sizes == 1
    species = species_of(records["m_n"])
    first_species = species[starts]
    pairs = np.flatnonzero(single[:-1] & single[1:] & (first_species[:-1] == names.index("Al")))
    pairs = pairs[rng.random(pairs.size) < FOLLOW_PROBABILITY]
    donors = rng.choice(np.flatnonzero(species == names.index("Co")), pairs.size)
    before, after = starts[pairs], starts[pairs + 1]
    records["m_n"][after] = records["m_n"][donors]
    records["tof"][after] = records["tof"][donors]
    records["det_x"][after] = records["det_x"][before] + rng.normal(0.0, FOLLOW_SPREAD_MM, pairs.size)
    records["det_y"][after] = records["det_y"][before] + rng.normal(0.0, FOLLOW_SPREAD_MM, pairs.size)
    records["pslep"][after] = 1
    return records


def write_dataset(folder: Path, *, dead_time: bool = False, succession: bool = False) -> tuple[Path, Path]:
    """Write `NAME.epos` and `NAME.rrng` into `folder` (`NAME_DEAD_TIME...` with `dead_time`,
    `NAME_SUCCESSION...` with `succession`; not both); returns their paths."""
    if dead_time and succession:
        raise ValueError("one variant at a time")
    folder.mkdir(parents=True, exist_ok=True)
    multiplicities, probabilities = observed_probabilities()
    m_n, mult, event = sd.dataset(
        EVENTS, DECAYS, SEED, multiplicities=tuple(multiplicities), probabilities=tuple(probabilities)
    )
    rng = np.random.default_rng(SEED + 1)
    n = m_n.size
    first = np.r_[True, event[1:] != event[:-1]]
    sizes = np.diff(np.r_[np.flatnonzero(first), n])

    records = np.zeros(n, dtype=EPOS_DTYPE)
    # A tip: depth 0..150 nm, radius growing from 20 nm with a half angle of about 6 degrees.
    z = np.sort(rng.uniform(0.0, 150.0, sizes.size))[np.repeat(np.arange(sizes.size), sizes)]
    z = z + rng.normal(0.0, 0.3, n)
    radius = (20.0 + 0.1 * z) * np.sqrt(rng.random(n))
    angle = rng.uniform(0.0, 2 * np.pi, n)
    records["x"] = radius * np.cos(angle)
    records["y"] = radius * np.sin(angle)
    records["z"] = z
    records["m_n"] = m_n
    records["tof"] = 70.0 * np.sqrt(np.maximum(m_n, 0.5)) + rng.exponential(2.0, n)
    records["v_dc"] = 4000.0 + 2000.0 * (np.arange(n) / n)
    records["v_pulse"] = 0.0
    det_radius = 38.0 * np.sqrt(rng.random(n))
    det_angle = rng.uniform(0.0, 2 * np.pi, n)
    records["det_x"] = det_radius * np.cos(det_angle)
    records["det_y"] = det_radius * np.sin(det_angle)
    # CONTRIBUTING.md, "Code conventions": ipp and pslep only on the first ion of an event.
    records["ipp"][first] = sizes
    records["pslep"][first] = rng.geometric(0.02, sizes.size)
    assert int(records["ipp"].sum()) == n and np.array_equal(np.repeat(sizes, sizes), mult)
    name = NAME
    if dead_time:
        records = _with_dead_time(records, sizes)
        assert int(records["ipp"].sum()) == records.size
        name = NAME_DEAD_TIME
    if succession:
        records = _with_succession(records, sizes)
        name = NAME_SUCCESSION

    epos_path = folder / f"{name}.epos"
    rrng_path = folder / f"{name}.rrng"
    records.tofile(epos_path)
    rrng_path.write_text(_rrng_text(sd.ranges()), encoding="utf-8")
    return epos_path, rrng_path


def al_high_share(det_radius_mm, depth_nm) -> np.ndarray:
    """The probability that an Al ion is Al2+ rather than Al+: 0.25 in the middle of the detector,
    0.05 at a radius of 30 mm, and 0.1 more at the bottom of the block than at its top."""
    rim = np.clip(np.asarray(det_radius_mm) / 30.0, 0.0, 1.0)
    return 0.25 - 0.2 * rim + 0.1 * np.asarray(depth_nm) / STRUCTURE_BOX[2]


def structure_ranges():
    """The range file of the structured dataset: Al+ and Al2+ (one species), Co+; each range +-3 sigma
    of its peak."""
    from lime_apt.io.rrng import RrngData

    sigma = STRUCTURE_REL_FWHM * sd.FWHM_TO_SIGMA
    peaks = [(AL_MASS / 2, 0), (AL_MASS, 0), (CO_MASS, 1)]
    return RrngData(
        species_names=["Al", "Co"],
        species_colors=[None, None],
        species_composition=[(("Al", 1),), (("Co", 1),)],
        n_atoms=np.array([1, 1], dtype=np.int64),
        range_lower=np.array([m * (1 - 3 * sigma) for m, _ in peaks]),
        range_upper=np.array([m * (1 + 3 * sigma) for m, _ in peaks]),
        range_species=np.array([s for _, s in peaks], dtype=np.int64),
        overlaps=[],
    )


def write_structured_dataset(folder: Path, measurement: int | None = None) -> tuple[Path, Path]:
    """Write `NAME_STRUCTURE.epos` and `.rrng` into `folder`, or with `measurement` k the k-th of the
    series (`NAME_SERIES<k>`; module docstring); returns their paths."""
    folder.mkdir(parents=True, exist_ok=True)
    series = measurement is not None
    k = measurement if series else 0
    rng = np.random.default_rng(STRUCTURE_SEED + (100 + k if series else 0))
    density = SERIES_DENSITY if series else STRUCTURE_DENSITY
    field_scale = (1 - SERIES_FIELD_STEP) ** k
    pme_scale = (1 - SERIES_PME_STEP) ** k
    box = np.asarray(STRUCTURE_BOX)
    centres = np.array([c for c, _ in STRUCTURE_SPHERES])
    radii = np.array([r for _, r in STRUCTURE_SPHERES])

    def inside(p):
        return (np.linalg.norm(p[:, None, :] - centres[None], axis=2) < radii).any(axis=1)

    def p_double(position):
        # the probability of a two-ion event that gives the local PME there: pme = 2p / (1 + p)
        pme = np.where(inside(position), PME_INSIDE, np.where(position[:, 2] < BOUNDARY_Z, PME_BELOW, PME_ABOVE))
        pme = pme * pme_scale
        return pme / (2 - pme)

    # Events of one or two ions; where there are more doubles, fewer events keep the ion density.
    lowest = min(PME_INSIDE, PME_ABOVE, PME_BELOW) * pme_scale
    p_min = lowest / (2 - lowest)
    position = rng.uniform(0, box, (rng.poisson(density * np.prod(box) / (1 + p_min)), 3))
    keep = rng.random(position.shape[0]) < (1 + p_min) / (1 + p_double(position))
    position = position[keep]
    position = position[np.argsort(-position[:, 2], kind="stable")]  # the top first
    sizes = 1 + (rng.random(position.shape[0]) < p_double(position))
    event = np.repeat(np.arange(sizes.size), sizes)
    n = event.size
    xyz = position[event] + rng.normal(0.0, 0.3, (n, 3))
    det = (xyz[:, :2] - box[:2] / 2) * DETECTOR_MM_PER_NM + rng.normal(0.0, 0.2, (n, 2))
    co = rng.random(n) < np.where(position[event, 2] < BOUNDARY_Z, CO_BELOW, CO_ABOVE)
    high = ~co & (rng.random(n) < field_scale * al_high_share(np.hypot(*det.T), box[2] - xyz[:, 2]))
    peak = np.where(co, CO_MASS, np.where(high, AL_MASS / 2, AL_MASS))
    m_n = peak * (1 + STRUCTURE_REL_FWHM * sd.FWHM_TO_SIGMA * rng.standard_normal(n))
    flat = rng.random(n) < STRUCTURE_BACKGROUND
    m_n[flat] = rng.uniform(5.0, 70.0, int(flat.sum()))

    records = np.zeros(n, dtype=EPOS_DTYPE)
    records["x"], records["y"], records["z"] = xyz.T
    records["m_n"] = m_n
    records["tof"] = 70.0 * np.sqrt(np.maximum(m_n, 0.5)) + rng.exponential(2.0, n)
    records["v_dc"] = 4000.0 + 2000.0 * (np.arange(n) / n)
    records["det_x"], records["det_y"] = det.T
    first = np.r_[True, event[1:] != event[:-1]]
    # CONTRIBUTING.md, "Code conventions": ipp and pslep only on the first ion of an event.
    records["ipp"][first] = sizes
    records["pslep"][first] = rng.geometric(0.02, sizes.size)
    assert int(records["ipp"].sum()) == n
    name = f"{NAME_SERIES}{k}" if series else NAME_STRUCTURE
    epos_path = folder / f"{name}.epos"
    rrng_path = folder / f"{name}.rrng"
    records.tofile(epos_path)
    rrng_path.write_text(_rrng_text(structure_ranges()), encoding="utf-8")
    return epos_path, rrng_path


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd() / "guide_data"
    for path in write_dataset(out):
        print(path, path.stat().st_size)
