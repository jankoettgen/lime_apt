"""Decay tracks with a fragment that is not in the range file: stage B of the track search
(issue #94, docs/user_guide.md#saxey-unranged-fragment).

Stage A (`lime_apt.analysis.dissociation.candidate_track_search`) finds tracks whose two fragments
are ions of the range file. This module looks for the others, without a list of channels to start
from, with a Hough-type vote over all straight lines of the pair map in reciprocal coordinates. It
computes what the study computed (`hough.py`, `channels.py`,
`pipeline.py`); every parameter below is the study's.

**Geometry.** With a pair of a double event folded onto x <= y and (u, v) = (1/x, 1/y), a decay
track is the straight segment from the node (q_a/m_a, q_b/m_b) to the parent end (p, p), p = n/M
(docs/user_guide.md#saxey-track). Its slope is -m_a/m_b whatever the charges, so a line through (p, p) is fixed by p and by
mu = m_a/M, the mass share of the fragment of lower m/q, and every point on it satisfies

    p = mu u + (1 - mu) v.

The charges only fix where the node lies on the line, at R = (u - v)/p = R_node.

**Maps** (`pair_maps`). Pairs of double events with neither ion within `VETO` F of a range
(F = FWHM/m), in cells of `CELL` F in ln(m/n): the real pairs, the event-mixing control of stage A
(its window, mixes and seed) and `NULL_SAMPLES` further mixes, each a pseudo-real sample with
nothing correlated in it. Also the spectrum of the doubles' ions per cell, in which
`unranged_peaks` finds peaks no range covers.

**Mask** (`cell_mask`). Peak lines of the ranges and of the peaks without a range (`VETO` F),
node zones (both ions within `NODE_ZONE` F of a peak line), a band of `DIAGONAL` F at the diagonal,
where all lines of one p meet, and the tracks already known -- the channels of the range file and
the tracks stage A found: `TRACK_MASK` F around every isotopologue track, `END_MASK` F around nodes
and parent ends.

**Votes** (`Hough`). Every cell is projected for every mu (steps of F / (2 `R_MAX`)) onto ln p
(bins of `P_BIN` F) and onto the segment of R it lies in (`R_EDGES`); the field is kept summed over
the segments up to each one (float32; the counts are whole numbers, so every sum in it is exact and
does not depend on the order or the number of threads).

**Channels, not lines** (`enumerate_channels`, `channel_lines`, `channel_stats`). The search space
is every two-body channel of the chosen elements (parent `PARENT_CHARGES`, up to `MAX_ATOMS` atoms)
with at least one fragment that is not an ion of the range file. Its isotopologue tracks are lines
(p_k, mu_k), those of one p bin merged (`merge_lines`), each read over a window of 1 F in ln p up
to the segment of its node and combined with the isotopic abundances w_k:

    Z = Li-Ma(R_eff, C_eff, s),  R_eff = sum_k w_k R_k * sum_k w_k / sum_k w_k^2  (C_eff alike),

effective counts that vary like a Poisson count. The pairs on the channel are estimated as
N = sum_k w_k (R_k - s C_k) / sum_k w_k^2. Rated: at least `MIN_PAIRS` estimated pairs, at least
`B_MIN` expected, at least half of the abundance on lines with mu in [`MU_EDGE`, 1 - `MU_EDGE`].

**Threshold.** The largest channel of every null sample (without the minimum of pairs) gives the
distribution of the maximum under "nothing correlated"; the threshold is the largest of `SIGNAL_Z`,
the largest null maximum and the `GUMBEL_FPR` quantile of a Gumbel distribution fitted to the
maxima (`gumbel_quantile`).

**Hits** one after the other (`search_maps`): the strongest channel, its pairs taken out of both
maps (the transform is linear), the statistic again; the channels that fall below the threshold
with it are its alternative formulas -- they explained the same pairs. A hit is a *structure*: its
formulas are suggestions, and in a dense isotope pattern neither the search nor an exact count
(`candidate_track_search` for one formula) tells them apart.

The observed multiplicity is the binomially thinned true one: a decay of which the detector misses
one fragment is not a double, so the numbers of pairs here are not comparable between instruments
of different detection efficiency without a correction.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import threading
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from lime_apt.analysis.decay_tracks import (
    DecayChannel,
    DecayIon,
    canonical_composition,
    make_channel,
    range_file_decay_ions,
)
from lime_apt.analysis.dissociation import (
    VETO,
    MirrorTest,
    ParentPeak,
    TrackClassifier,
    in_intervals,
    mirror_test,
    parent_peaks,
    peak_intervals,
)
from lime_apt.core.pairs import CONTROL_MIXES, Cancelled, EventMixingControl
from lime_apt.io.rrng import RrngData, assign_species

# --- the parameters of the stage B study (issue #94, not published) -------------------------------
CELL = 0.25  # map cell, F in ln(m/n)
P_BIN = 0.5  # bin of ln p, F; a line's window is two bins = 1 F
R_EDGES = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.0)  # segments of a line by R = (u - v)/p
R_MAX = R_EDGES[-1]
B_MIN = 0.1  # channels with fewer expected pairs (s x control) are not rated
MU_EDGE = 0.05  # lines with mu outside [MU_EDGE, 1 - MU_EDGE] run along peak tails: not rated
MIN_PAIRS = 20.0  # estimated pairs a hit needs (stage A: about 20 pairs is the floor per channel)
MIN_KEPT_WEIGHT = 0.5  # share of a channel's abundance that must lie on rated lines
NODE_ZONE = 3.0  # node zone: both ions within this many F of a peak line
DIAGONAL = 3.0  # band at the diagonal, F
TRACK_MASK = 2.5  # known tracks: within this many F of an isotopologue track
END_MASK = 3.0  # known tracks: around node and parent end, F
NULL_SAMPLES = 40
SIGNAL_Z = 5.0
GUMBEL_FPR = 0.01
MAX_HITS = 60
MAX_ATOMS = 10
PARENT_CHARGES = (2, 3)
CONTROL_WINDOW = 100
CONTROL_SEED = 0
# peaks without a range (`unranged_peaks`; report, section C)
PEAK_Z = 6.0  # one-sided Poisson tail as z
PEAK_MIN = 10.0  # ions above the background in the window of 1 F
BACKGROUND_FLOOR = 1.0  # background per window of 1 F at least this
PEAK_RATIO = 1.3
NEAR_RANGE = 4.0  # F: a peak this close to a range is likely its tail
BACKGROUND_HALF = 50  # cells (12.5 F) on each side of the running median

_EULER = 0.5772156649
# products of one Hough job: (mu rows) x (cells) and (mu rows) x (p bins) x (segments)
_JOB_ELEMENTS = 4e6


def _check(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled


# --- the pair map ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Grid:
    """Square map in (ln x, ln y), x <= y: `n` cells of `cell` in ln(m/n) from `l0` to `l1`; cell
    number ix * n + iy."""

    l0: float
    l1: float
    cell: float
    n: int
    F: float
    # the m/n bounds asked for (Da); the map ends at the next cell edge above the upper one
    lower: float = 0.0
    upper: float = 0.0

    @classmethod
    def of(cls, lo: float, hi: float, rel_fwhm: float) -> Grid:
        """The map over m/n from `lo` to `hi` (Da) at the peak width `rel_fwhm`."""
        if not 0 < lo < hi:
            raise ValueError("the mass range must be 0 < lower < upper")
        if rel_fwhm <= 0:
            raise ValueError("rel_fwhm must be > 0")
        cell = CELL * rel_fwhm
        l0, l1 = math.log(lo), math.log(hi)
        n = math.ceil((l1 - l0) / cell)
        return cls(l0, l0 + n * cell, cell, n, float(rel_fwhm), float(lo), float(hi))

    def centres(self) -> np.ndarray:
        return self.l0 + (np.arange(self.n) + 0.5) * self.cell

    def cell_xy(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """ln x and ln y of the centres of the cells `idx`."""
        ix, iy = np.divmod(np.asarray(idx, np.int64), self.n)
        return self.l0 + (ix + 0.5) * self.cell, self.l0 + (iy + 0.5) * self.cell

    def cells_of(self, lx: np.ndarray, ly: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Cell number of each folded pair inside the map, and which pairs are inside."""
        ix = np.floor((lx - self.l0) / self.cell).astype(np.int64)
        iy = np.floor((ly - self.l0) / self.cell).astype(np.int64)
        ok = (ix >= 0) & (iy < self.n)
        return ix[ok] * self.n + iy[ok], ok


@dataclass(frozen=True)
class PairMaps:
    """`pair_maps`: the cells that hold pairs and their counts (sorted cell numbers, int32 counts)
    of the real pairs, of the control (`mixes` mixes together) and of every null sample; the
    doubles' ion spectrum per cell of ln(m/n); `n_real` real pairs with a partner in the control
    (on and off the veto), `n_doubles` pairs of double events."""

    grid: Grid
    real: tuple[np.ndarray, np.ndarray]
    control: tuple[np.ndarray, np.ndarray]
    nulls: tuple[tuple[np.ndarray, np.ndarray], ...]
    spectrum: np.ndarray
    n_real: int
    n_doubles: int
    mixes: int = CONTROL_MIXES
    window: int = CONTROL_WINDOW
    seed: int = CONTROL_SEED

    def cache_nbytes(self) -> int:
        arrays = [*self.real, *self.control, self.spectrum, *(a for null in self.nulls for a in null)]
        return int(sum(a.nbytes for a in arrays))


def _merge(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """The (cells, counts) of several blocks as one sorted map."""
    if not parts:
        return np.empty(0, np.int64), np.empty(0, np.int32)
    idx = np.concatenate([p[0] for p in parts])
    cnt = np.concatenate([p[1] for p in parts])
    cells, inverse = np.unique(idx, return_inverse=True)
    return cells.astype(np.int64), np.bincount(inverse, weights=cnt, minlength=cells.size).astype(np.int32)


def pair_maps(
    m_n: np.ndarray,
    event: np.ndarray,
    mult: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    ranges: RrngData,
    grid: Grid,
    *,
    n_null: int = NULL_SAMPLES,
    window: int = CONTROL_WINDOW,
    mixes: int = CONTROL_MIXES,
    seed: int = CONTROL_SEED,
    n_threads: int | None = None,
    cancel: threading.Event | None = None,
    block_size: int | None = None,
) -> PairMaps:
    """The pair maps of the doubles among the pairs `(i, j)` (module docstring, "Maps"). The
    control is stage A's (`EventMixingControl` with `window`, `seed`, the first `mixes` mixes); the
    `n_null` mixes drawn after them are the null samples. Block-wise, can be cancelled; whole-number
    counts per cell, so the result does not depend on `n_threads` or `block_size`."""
    event = np.asarray(event)
    i, j = np.asarray(i), np.asarray(j)
    doubles = np.asarray(mult)[i] == 2
    i, j = i[doubles], j[doubles]
    del doubles
    veto = peak_intervals(ranges, grid.F, VETO)
    step = 1 << 22
    spectrum = np.zeros(grid.n, np.int64)
    for ions in (i, j):
        for start in range(0, ions.size, step):
            _check(cancel)
            lm = np.log(np.asarray(m_n[np.sort(ions[start : start + step])], np.float64).clip(1e-9))
            k = np.floor((lm - grid.l0) / grid.cell).astype(np.int64)
            spectrum += np.bincount(k[(k >= 0) & (k < grid.n)], minlength=grid.n)
    blocks = {} if block_size is None else {"block_size": block_size}
    control = EventMixingControl(event, i, j, window, np.random.default_rng(seed), cancel=cancel, **blocks)
    if n_threads is None:
        from lime_apt.core.threads import thread_count

        per_thread = 96 * min(control.block_size, max(i.size, 1))
        n_threads = thread_count(per_thread, n_blocks=-(-i.size // control.block_size), purpose="pair maps of the track search")

    def count(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(m_n[a], np.float64)
        y = np.asarray(m_n[b], np.float64)
        ok = (x > 0) & (y > 0)
        lx, ly = np.log(np.minimum(x[ok], y[ok])), np.log(np.maximum(x[ok], y[ok]))
        keep = ~(in_intervals(lx, veto) | in_intervals(ly, veto))
        idx, _ = grid.cells_of(lx[keep], ly[keep])
        return np.unique(idx, return_counts=True)

    real = _merge(list(control.count_real(count, n_threads)))
    ctrl_parts: list = []
    ctrl = None
    nulls = []
    for mix_no, mix in enumerate(control.count_mixes(count, mixes + max(int(n_null), 0), n_threads)):
        parts = list(mix)
        if mix_no < mixes:
            ctrl_parts += parts
            if mix_no == mixes - 1:
                ctrl = _merge(ctrl_parts)
                ctrl_parts = []
        else:
            nulls.append(_merge(parts))
    return PairMaps(grid, real, ctrl, tuple(nulls), spectrum, int(control.n_real), int(i.size), mixes, window, seed)


# --- peaks without a range ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnrangedPeak:
    """A peak of the doubles' spectrum that no range covers: m/n of its maximum and the extent of
    its significant cells (Da), the ions above the background in the extent, the background and the
    significance at the maximum, and whether it lies within `NEAR_RANGE` F of a range (then it is
    likely the tail or a neighbor of a ranged peak)."""

    centre: float
    lo: float
    hi: float
    counts: float
    background: float
    z: float
    near_range: bool


def _running_nanmedian(a: np.ndarray, half: int) -> np.ndarray:
    pad = np.pad(a, half, mode="constant", constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1)
    out = np.empty(a.size)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
        for s in range(0, a.size, 4096):  # nanmedian of all windows at once would copy them
            out[s : s + 4096] = np.nanmedian(windows[s : s + 4096], axis=1)
    return out


def unranged_peaks(spectrum: np.ndarray, grid: Grid, ranges: RrngData) -> tuple[list[UnrangedPeak], np.ndarray]:
    """Peaks of the doubles' ion spectrum (`spectrum`: counts per map cell of ln m/n) that no range
    covers: the sum over a window of 1 F against the running median over +-`BACKGROUND_HALF` cells
    (cells within `NODE_ZONE` F of a range left out, at least `BACKGROUND_FLOOR`), at least `PEAK_Z`
    sigma (one-sided Poisson tail), `PEAK_RATIO` times the background and `PEAK_MIN` ions above it,
    outside the peak-line veto. Returns the peaks and their mask intervals in ln(m/n): the extent of
    the significant cells widened by `VETO` F."""
    from scipy.special import gammainc, ndtri

    F = grid.F
    centres = grid.centres()
    in_veto = in_intervals(centres, peak_intervals(ranges, F, VETO))
    per_f = round(1 / CELL)
    s = np.convolve(spectrum.astype(np.float64), np.ones(per_f), mode="same")
    base = spectrum.astype(np.float64).copy()
    base[in_intervals(centres, peak_intervals(ranges, F, NODE_ZONE))] = np.nan
    bg = _running_nanmedian(base, BACKGROUND_HALF) * per_f
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
        overall = np.nanmedian(base) * per_f
    bg = np.where(np.isfinite(bg), bg, overall)
    bg = np.maximum(bg, BACKGROUND_FLOOR)
    # one-sided Poisson tail P(N >= s | bg) = P(s, bg) (regularised lower incomplete gamma), as z
    tail = gammainc(np.maximum(s, 1e-9), bg)
    z = -ndtri(np.clip(tail, 1e-300, 1.0))
    hot = (z >= PEAK_Z) & (s >= PEAK_RATIO * bg) & (s - bg >= PEAK_MIN) & ~in_veto
    peaks, intervals = [], []
    near = peak_intervals(ranges, F, NEAR_RANGE)
    k = 0
    while k < hot.size:
        if not hot[k]:
            k += 1
            continue
        e = k
        while e + 1 < hot.size and hot[e + 1]:
            e += 1
        top = k + int(np.argmax(s[k : e + 1]))
        lo_l, hi_l = centres[k] - grid.cell / 2, centres[e] + grid.cell / 2
        excess = float(np.sum(spectrum[k : e + 1]) - np.sum(bg[k : e + 1]) / per_f)
        peaks.append(UnrangedPeak(
            float(np.exp(centres[top])), float(np.exp(lo_l)), float(np.exp(hi_l)), excess, float(bg[top]), float(z[top]),
            bool(in_intervals(np.array([centres[top]]), near)[0]),
        ))  # fmt: skip
        intervals.append((lo_l - VETO * F, hi_l + VETO * F))
        k = e + 1
    return peaks, np.array(sorted(intervals), dtype=np.float64).reshape(-1, 2)


# --- the mask ----------------------------------------------------------------------------------------


def cell_mask(
    grid: Grid,
    ranges: RrngData,
    idx: np.ndarray,
    *,
    unranged: np.ndarray | None = None,
    channels: Sequence[DecayChannel] = (),
    diagonal: float = DIAGONAL,
    cancel: threading.Event | None = None,
) -> np.ndarray:
    """True for every map cell of `idx` that is masked (module docstring, "Mask"): `unranged` the
    intervals of `unranged_peaks`, `channels` the known tracks. The pair veto is applied to the
    pairs already; it is repeated here on the cell centre for the cells it only grazes."""
    F = grid.F
    lx, ly = grid.cell_xy(idx)
    lines = [peak_intervals(ranges, F, VETO)]
    zone_lines = [peak_intervals(ranges, F, NODE_ZONE)]
    if unranged is not None and unranged.size:
        lines.append(unranged)
        widen = (NODE_ZONE - VETO) * F
        zone_lines.append(unranged + np.array([-widen, widen]))
    line_iv = np.array(sorted(map(tuple, np.concatenate(lines))), dtype=np.float64).reshape(-1, 2)
    zone_iv = np.array(sorted(map(tuple, np.concatenate(zone_lines))), dtype=np.float64).reshape(-1, 2)
    masked = in_intervals(lx, line_iv) | in_intervals(ly, line_iv)
    masked |= in_intervals(lx, zone_iv) & in_intervals(ly, zone_iv)
    if diagonal > 0:
        masked |= (ly - lx) < diagonal * F
    channels = tuple(c for c in channels if not c.degenerate)
    if channels:
        classifier = TrackClassifier(channels, F, node_radius=END_MASK, parent_radius=END_MASK, side_outer=TRACK_MASK)
        todo = np.flatnonzero(~masked)
        for s in range(0, todo.size, 1 << 16):
            _check(cancel)
            sel = todo[s : s + (1 << 16)]
            r = classifier.classify(lx[sel], ly[sel], np.zeros(sel.size, bool))
            hit = (r["d_node"] <= END_MASK * F) | (r["d_parent"] <= END_MASK * F) | (r["d_track"] <= TRACK_MASK * F)
            masked[sel[hit]] = True
    return masked


# --- the Hough transform -------------------------------------------------------------------------------


class Hough:
    """Accumulator over (mu, ln p, segment). mu bins of F / (2 R_MAX): at R = R_MAX a step in mu
    moves the line by at most half a p bin; cells that never reach a larger R than R_g
    (y/x - 1 <= R_g) use a coarser step F / (2 R_g), upsampled (exact to the same half-bin bound)."""

    def __init__(self, grid: Grid, n_threads: int | None = None, cancel: threading.Event | None = None) -> None:
        self.grid = grid
        F = grid.F
        self.dmu = F / (2 * R_MAX)
        self.n_mu = math.ceil(1 / self.dmu)
        self.dp = P_BIN * F
        self.lp0 = -grid.l1
        self.n_p = math.ceil((grid.l1 - grid.l0) / self.dp) + 1
        self.edges = np.array(R_EDGES)
        self.n_seg = self.edges.size - 1
        self._cancel = cancel
        if n_threads is None:
            from lime_apt.core.threads import thread_count

            # per job about ten arrays of `_JOB_ELEMENTS` numbers; the fields themselves are fixed
            n_threads = thread_count(int(80 * _JOB_ELEMENTS), 4 * self.nbytes, purpose="Hough transform of the track search")
        self.n_threads = n_threads

    @property
    def nbytes(self) -> int:
        """Bytes of one field."""
        return self.n_mu * self.n_p * self.n_seg * 4

    def mu_of(self, k) -> np.ndarray:
        return (np.asarray(k) + 0.5) * self.dmu

    def transform(self, idx: np.ndarray, cnt: np.ndarray) -> np.ndarray:
        """The field of the cells `idx` with the counts `cnt`, summed over the segments up to each
        one: shape (n_mu, n_p, n_seg), float32. Whole numbers throughout, so it does not depend on
        how the work is split over threads."""
        from lime_apt.core.threads import ordered_map

        lx, ly = self.grid.cell_xy(idx)
        u, v = np.exp(-lx), np.exp(-ly)
        w = np.asarray(cnt, np.float64)
        ratio = np.exp(ly - lx) - 1
        group = np.minimum(np.searchsorted(self.edges[1:], ratio, side="left"), self.n_seg - 1)
        out = np.zeros((self.n_mu, self.n_p, self.n_seg), np.float32)
        n_p, n_seg = self.n_p, self.n_seg
        jobs = []
        for g in range(n_seg):
            sel = np.flatnonzero(group == g)
            if not sel.size:
                continue
            f = max(1, int(R_MAX // self.edges[g + 1])) if g < n_seg - 1 else 1
            n_coarse = math.ceil(self.n_mu / f)
            chunk = max(1, int(min(_JOB_ELEMENTS // sel.size, _JOB_ELEMENTS // (n_p * n_seg))))
            for k0 in range(0, n_coarse, chunk):
                jobs.append((sel, f, k0, min(n_coarse, k0 + chunk)))

        def run(job):
            sel, f, k0, k1 = job
            mu = (np.arange(k0, k1) * f + f / 2) * self.dmu
            P = mu[:, None] * u[sel] + (1 - mu[:, None]) * v[sel]
            pb = np.floor((np.log(P) - self.lp0) / self.dp).astype(np.int64)
            R = (u[sel] - v[sel]) / P
            seg = np.searchsorted(self.edges, R, side="right") - 1
            ok = (R <= R_MAX) & (seg >= 0) & (pb >= 0) & (pb < n_p)
            key = ((np.arange(k1 - k0)[:, None] * n_p + pb) * n_seg + seg)[ok]
            ww = np.broadcast_to(w[sel], P.shape)[ok]
            res = np.bincount(key, weights=ww, minlength=(k1 - k0) * n_p * n_seg)
            return f, k0, res.astype(np.float32).reshape(k1 - k0, n_p, n_seg)

        for f, k0, res in ordered_map(run, jobs, self.n_threads, self._cancel):
            fine = np.repeat(res, f, axis=0) if f > 1 else res
            lo = k0 * f
            hi = min(self.n_mu, lo + fine.shape[0])
            out[lo:hi] += fine[: hi - lo]
        np.cumsum(out, axis=2, out=out)
        return out


def li_ma(on: np.ndarray, off: np.ndarray, alpha: float) -> np.ndarray:
    """Significance of `on` counts against `off` counts with the exposure ratio `alpha` (expected
    on = alpha x off): Li & Ma, ApJ 272 (1983) 317, eq. 17, with the sign of on - alpha off. The
    likelihood ratio for Poisson counts, the error of the control in it; 0 log 0 = 0."""
    on = np.maximum(on, 0.0)
    off = np.maximum(off, 0.0)
    total = on + off
    with np.errstate(invalid="ignore", divide="ignore"):
        t1 = np.where(on > 0, on * np.log((1 + alpha) / alpha * on / total), 0.0)
        t2 = np.where(off > 0, off * np.log((1 + alpha) * off / total), 0.0)
        z = np.sqrt(np.maximum(2 * (t1 + t2), 0.0))
    return np.where(total > 0, np.sign(on - alpha * off) * z, 0.0)


def gumbel_quantile(maxima: np.ndarray, fpr: float) -> float:
    """The z that the largest channel of a null sample exceeds with probability `fpr`, from a
    Gumbel distribution fitted to `maxima` by its moments."""
    m, sd = float(np.mean(maxima)), float(np.std(maxima, ddof=1))
    beta = sd * math.sqrt(6) / math.pi
    loc = m - _EULER * beta
    return loc - beta * math.log(-math.log(1 - fpr))


# --- the channels ----------------------------------------------------------------------------------------


def ion_key(ion: DecayIon) -> tuple:
    return (ion.composition, ion.charge)


def molecular_elements(ranges: RrngData) -> list[str]:
    """The elements of the range file's molecular ions, sorted; all its elements if it has none."""
    ions, _ = range_file_decay_ions(ranges)
    molecular = sorted({e for ion in ions if ion.n_atoms > 1 for e, _ in ion.composition})
    return molecular or sorted({e for comp in ranges.species_composition for e, _ in comp})


def range_file_elements(ranges: RrngData) -> list[str]:
    """Every element of the range file's species, sorted (the elements that can be chosen)."""
    return sorted({e for comp in ranges.species_composition for e, _ in comp})


# --- the defaults of the user interface (issue #94, after the first measurements) -----------------

DEFAULT_QUANTILES = (0.001, 0.999)  # of the doubles' ions' m/n: the default m/n range
MASS_STEP = 0.1  # Da: the default range is rounded outward to this (the fields' resolution)
MIN_UPPER = 1000.0  # Da: the default upper bound is at least this (heavy parents' fragments, issue #94)
MIN_ELEMENT_SHARE = 0.01  # share of the ranged atoms an element needs to be checked by default
_SPECTRUM_BIN = 1e-4  # in ln(m/n): the spectrum the quantiles are read from
_SPECTRUM_LOW, _SPECTRUM_HIGH = math.log(1e-3), math.log(1e5)
_DEFAULT_BLOCK = 1 << 22


def doubles_mass_range(
    m_n: np.ndarray,
    mult: np.ndarray,
    quantiles: tuple[float, float] = DEFAULT_QUANTILES,
    *,
    step: float = MASS_STEP,
    min_upper: float = MIN_UPPER,
    block_size: int = _DEFAULT_BLOCK,
    cancel: threading.Event | None = None,
) -> tuple[float, float]:
    """The m/n range (Da) from the `quantiles[0]` to the `quantiles[1]` quantile of the m/n of the
    ions of double events (`mult == 2`), rounded outward to `step`: the lower bound down (at least
    `step`), the upper one up and to at least `min_upper` (a decay of a heavy parent has a fragment
    beyond the 99.9 % quantile by its nature: on a large chalcogenide dataset the quantile lost two of the
    study's structures with a fragment above it; 0 to take the quantile alone). Block-wise: the quantiles are read from a spectrum in bins of
    `_SPECTRUM_BIN` in ln(m/n), at the outer edge of the bin they fall in, so the range holds the
    exact quantiles. (The pair map's grid starts at the lower bound and ends at the cell edge at or
    above the upper one, so both are edges of the map.) Raises ValueError without a double event."""
    if not 0.0 <= quantiles[0] < quantiles[1] <= 1.0:
        raise ValueError("quantiles must be 0 <= lower < upper <= 1")
    n_bins = math.ceil((_SPECTRUM_HIGH - _SPECTRUM_LOW) / _SPECTRUM_BIN)
    counts = np.zeros(n_bins, np.int64)
    for start in range(0, len(m_n), block_size):
        _check(cancel)
        values = np.asarray(m_n[start : start + block_size], np.float64)
        values = values[(np.asarray(mult[start : start + block_size]) == 2) & np.isfinite(values) & (values > 0)]
        k = np.floor((np.log(values) - _SPECTRUM_LOW) / _SPECTRUM_BIN).astype(np.int64)
        counts += np.bincount(np.clip(k, 0, n_bins - 1), minlength=n_bins)
    total = int(counts.sum())
    if total == 0:
        raise ValueError("no ion of a double event")
    cumulative = np.cumsum(counts)
    # the bins holding the order statistics at the two quantiles; their outer edges
    first = int(np.searchsorted(cumulative, max(1, math.floor(quantiles[0] * (total - 1)) + 1)))
    last = int(np.searchsorted(cumulative, min(total, math.ceil(quantiles[1] * (total - 1)) + 1)))
    low = math.exp(_SPECTRUM_LOW + first * _SPECTRUM_BIN)
    high = math.exp(_SPECTRUM_LOW + (last + 1) * _SPECTRUM_BIN)
    lower = max(step, math.floor(low / step + 1e-9) * step)
    upper = max(math.ceil(high / step - 1e-9) * step, min_upper)
    return round(lower, 6), round(upper, 6)


def ranged_atom_shares(
    m_n: np.ndarray, ranges: RrngData, *, block_size: int = _DEFAULT_BLOCK, cancel: threading.Event | None = None
) -> dict[str, float]:
    """Each element's share of the ranged atoms: every ion in a range (all ranges of `ranges`; ions
    on overlapping ranges of two species left out, as in `composition.atomic_composition`) adds the
    atoms of its species. Elements of `ranges` without an ion get 0; all 0 without a ranged ion."""
    n_species = len(ranges.species_names)
    ions = np.zeros(n_species, np.int64)
    for start in range(0, len(m_n), block_size):
        _check(cancel)
        index = assign_species(np.asarray(m_n[start : start + block_size]), ranges, on_overlap="mark")
        ions += np.bincount(index[index >= 0], minlength=n_species)[:n_species]
    atoms = dict.fromkeys(range_file_elements(ranges), 0)
    for species, composition in enumerate(ranges.species_composition):
        for element, count in composition:
            atoms[element] += int(ions[species]) * count
    total = sum(atoms.values())
    return {element: (n / total if total else 0.0) for element, n in atoms.items()}


def default_elements(shares: dict[str, float], choices: Sequence[str], minimum: float = MIN_ELEMENT_SHARE) -> tuple[str, ...]:
    """The elements of `choices` that make up at least `minimum` of the ranged atoms (`shares`)."""
    return tuple(sorted(e for e in choices if shares.get(e, 0.0) >= minimum))


def _compositions(elements, max_atoms: int):
    elements = sorted(elements)
    for total in range(2, max_atoms + 1):
        for combo in itertools.combinations_with_replacement(elements, total):
            yield canonical_composition([(e, 1) for e in combo])


def _splits(composition):
    elements = [e for e, _ in composition]
    counts = [c for _, c in composition]
    for take in itertools.product(*[range(c + 1) for c in counts]):
        rest = [c - t for c, t in zip(counts, take, strict=True)]
        if sum(take) == 0 or sum(rest) == 0:
            continue
        a = canonical_composition([(e, t) for e, t in zip(elements, take, strict=True) if t])
        b = canonical_composition([(e, r) for e, r in zip(elements, rest, strict=True) if r])
        yield a, b  # the complement comes as its own `take`; duplicates are dropped by label


def enumerate_channels(
    ranges: RrngData,
    elements: Sequence[str],
    *,
    max_atoms: int = MAX_ATOMS,
    charges: Sequence[int] = PARENT_CHARGES,
    cancel: threading.Event | None = None,
) -> tuple[DecayChannel, ...]:
    """Every two-body channel of `elements` (parent charge in `charges`, 2 to `max_atoms` atoms,
    fragments of charge >= 1) with at least one fragment that is not an ion of `ranges`, not
    degenerate; number 0 (a hit gets its number)."""
    ranged = {ion_key(ion) for ion in range_file_decay_ions(ranges)[0]}
    seen, out = set(), []
    for composition in _compositions(elements, max_atoms):
        _check(cancel)
        for n in charges:
            parent = DecayIon(composition, n)
            for a_comp, b_comp in _splits(composition):
                for q_a in range(1, n):
                    a, b = DecayIon(a_comp, q_a), DecayIon(b_comp, n - q_a)
                    if ion_key(a) in ranged and ion_key(b) in ranged:
                        continue
                    channel = make_channel(0, parent, a, b)
                    if channel.degenerate or channel.label in seen:
                        continue
                    seen.add(channel.label)
                    out.append(channel)
    return tuple(out)


@dataclass
class ChannelLines:
    """The lines of all channels in the accumulator: per line its mu bin `k`, the first p bin `b`
    of its window and the segment `seg` of its node, its weight and channel number; `p`, `mu` and
    `r_node` of the (merged) line; per channel `kept_weight`, the abundance on lines inside the map
    and the mu range."""

    k: np.ndarray
    b: np.ndarray
    seg: np.ndarray
    weight: np.ndarray
    channel: np.ndarray
    channels: tuple[DecayChannel, ...]
    p: np.ndarray
    mu: np.ndarray
    r_node: np.ndarray
    kept_weight: np.ndarray


def merge_lines(p, mu, r_node, b, w):
    """The isotopologue lines of one channel as the accumulator sees them: one line per p bin, the
    weights of all its tracks added, mu and p weight-averaged, R_node the largest. Combinations of
    the same total mass (126Te + 146Ge2 and 128Te + 144Ge2) have the same p and a mu a few per mil
    apart; as separate lines they count the same pairs several times (in the study that raised the
    null maxima of an isotope-rich case without decays from 3.4 +- 0.6 to 6.2 +- 1.3). The cost: a
    track whose same-p combinations separate before their node is counted only near the averaged
    line."""
    order = np.argsort(b, kind="stable")
    p, mu, r_node, b, w = p[order], mu[order], r_node[order], b[order], w[order]
    new_group = np.r_[True, b[1:] != b[:-1]]
    gid = np.cumsum(new_group) - 1
    total = np.bincount(gid, weights=w)
    mu_m = np.bincount(gid, weights=w * mu) / total
    p_m = np.bincount(gid, weights=w * p) / total
    r_m = np.maximum.reduceat(r_node, np.flatnonzero(new_group))
    return p_m, mu_m, r_m, b[new_group], total


def channel_lines(hough: Hough, channels: Sequence[DecayChannel]) -> ChannelLines:
    n_p, n_seg = hough.n_p, hough.n_seg
    ks, bs, segs, wt, chn, ps, mus, rs = [], [], [], [], [], [], [], []
    kept = np.zeros(len(channels))
    for c, ch in enumerate(channels):
        q_a, q_b = ch.fragment_a.charge, ch.fragment_b.charge
        n = q_a + q_b
        M = ch.track_mass_a + ch.track_mass_b
        p = n / M
        mu = ch.track_mass_a / M
        r_node = (q_a / ch.track_mass_a - q_b / ch.track_mass_b) / p
        b = np.rint((np.log(p) - hough.lp0) / hough.dp - 1).astype(np.int64)
        ok = (mu >= MU_EDGE) & (mu <= 1 - MU_EDGE) & (b >= 0) & (b < n_p - 1) & (r_node > 0)
        kept[c] = float(ch.track_weight[ok].sum())
        if not ok.any():
            continue
        p, mu, r_node, b, w0 = p[ok], mu[ok], r_node[ok], b[ok], ch.track_weight[ok]
        if p.size > 1:
            p, mu, r_node, b, w0 = merge_lines(p, mu, r_node, b, w0)
        k = np.floor(mu / hough.dmu).astype(np.int64)
        seg = np.clip(np.searchsorted(hough.edges, r_node, side="right") - 1, 0, n_seg - 1)
        inside = (k >= 0) & (k < hough.n_mu)
        p, mu, r_node, b, w0, k, seg = (x[inside] for x in (p, mu, r_node, b, w0, k, seg))
        if not p.size:
            continue
        # lines a channel maps to twice are one, their weights added (in the order of the flat index)
        flat = (k * n_p + b) * n_seg + seg
        unique, first, inverse = np.unique(flat, return_index=True, return_inverse=True)
        ks.append(unique // (n_p * n_seg))
        bs.append(unique // n_seg % n_p)
        segs.append(unique % n_seg)
        wt.append(np.bincount(inverse, weights=w0))
        chn.append(np.full(unique.size, c))
        ps.append(p[first])
        mus.append(mu[first])
        rs.append(r_node[first])

    def cat(xs, dtype):
        return np.concatenate(xs).astype(dtype) if xs else np.empty(0, dtype)

    return ChannelLines(
        cat(ks, np.int64), cat(bs, np.int64), cat(segs, np.int64), cat(wt, np.float64), cat(chn, np.int64), tuple(channels),
        cat(ps, np.float64), cat(mus, np.float64), cat(rs, np.float64), kept,
    )  # fmt: skip


def _line_counts(field: np.ndarray, lines: ChannelLines) -> np.ndarray:
    """Per line the pairs in its window of two p bins, over the segments up to its node's."""
    return field[lines.k, lines.b, lines.seg].astype(np.float64) + field[lines.k, lines.b + 1, lines.seg].astype(np.float64)


@dataclass
class ChannelStats:
    """Per channel: the Li-Ma significance (0 where it is not rated), the estimated pairs on it,
    the expected pairs (s x control over its lines) and whether it is rated."""

    z: np.ndarray
    pairs: np.ndarray
    expected: np.ndarray
    rated: np.ndarray


def channel_stats(real: np.ndarray, control: np.ndarray, s: float, lines: ChannelLines, min_pairs: float = MIN_PAIRS) -> ChannelStats:
    """The channel statistic of the module docstring from the fields `real` and `control`
    (`Hough.transform`), s the ratio of real to control pairs expected."""
    n = len(lines.channels)
    R = _line_counts(real, lines)
    C = _line_counts(control, lines)
    w = lines.weight
    sw = np.bincount(lines.channel, weights=w, minlength=n)
    w2 = np.bincount(lines.channel, weights=w * w, minlength=n)
    wr = np.bincount(lines.channel, weights=w * R, minlength=n)
    wc = np.bincount(lines.channel, weights=w * C, minlength=n)
    expected = np.bincount(lines.channel, weights=s * C, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.where(w2 > 0, sw / w2, 0.0)
        z = li_ma(wr * scale, wc * scale, s)
        pairs = np.where(w2 > 0, (wr - s * wc) / w2, 0.0)
        z = np.where((s * wc * scale >= B_MIN) & (w2 > 0), z, 0.0)
    rated = (lines.kept_weight >= MIN_KEPT_WEIGHT) & (pairs >= min_pairs)
    return ChannelStats(np.where(rated, z, 0.0), pairs, expected, rated)


def on_channel(hough: Hough, lines: ChannelLines, c: int, idx: np.ndarray) -> np.ndarray:
    """The cells of `idx` on the lines of channel `c` as the accumulator counted them: in the p
    window of each line, widened by one bin on each side, up to the end of its node's segment."""
    sel = lines.channel == c
    lx, ly = hough.grid.cell_xy(idx)
    u, v = np.exp(-lx), np.exp(-ly)
    out = np.zeros(idx.size, bool)
    for kk, bb, sh in zip(lines.k[sel], lines.b[sel], lines.seg[sel], strict=True):
        mu = hough.mu_of(kk)
        P = mu * u + (1 - mu) * v
        pb = np.floor((np.log(P) - hough.lp0) / hough.dp)
        out |= (pb >= bb - 1) & (pb < bb + 3) & ((u - v) / P <= hough.edges[sh + 1])
    return out


# --- the search -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackFormula:
    """One formula of a structure: the channel, its significance and estimated pairs before any
    hit was taken out, whether its parent and fragments are ions of the range file, and the mass
    spectrum at the parent's m/n (`parent_peaks`; None if not counted)."""

    channel: DecayChannel
    z_first: float
    pairs_first: float
    parent_ranged: bool
    a_ranged: bool
    b_ranged: bool
    parent_peak: ParentPeak | None = None


@dataclass(frozen=True)
class TrackStructure:
    """A hit of the search: a structure on the map and the formulas that explain it. `formulas[0]`
    is the one of the highest significance when the hit was accepted (`z`, `pairs`, `expected` are
    its values then), the others lost their signal when its pairs were taken out. `parent_mn` and
    `mu` are the first formula's apparent parent m/n (1/p, Da) and mass share of the fragment of
    lower m/q. `number` counts the hits from 1 in the order accepted. `mirror` is the mirror test of
    the first formula (`lime_apt.analysis.dissociation.mirror_test`, as in stage A's list; None for
    a track too short for it or before it is counted): a hint, not a criterion."""

    number: int
    formulas: tuple[TrackFormula, ...]
    z: float
    pairs: float
    expected: float
    mirror: MirrorTest | None = None

    @property
    def channel(self) -> DecayChannel:
        return self.formulas[0].channel

    @property
    def parent_mn(self) -> float:
        return float(self.channel.parent.mass_to_charge)

    @property
    def mu(self) -> float:
        return float(self.channel.fragment_a.mass / self.channel.parent.mass)


@dataclass(frozen=True)
class UnrangedTrackSearch:
    """`search_maps`: the hits in the order accepted; the threshold and what it is the largest of
    (`SIGNAL_Z`, `null_max_largest`, `gumbel_threshold`); the largest channel of every null sample;
    the largest channel of the real sample without the minimum of pairs; the channels searched and
    rated; the elements, peak width and mass range used; the peaks without a range that were
    masked; how many known tracks were masked; the pairs in the maps before and after the mask."""

    hits: tuple[TrackStructure, ...]
    threshold: float
    null_max: tuple[float, ...]
    gumbel_threshold: float
    real_max: float
    n_channels: int
    n_rated: int
    elements: tuple[str, ...]
    rel_fwhm: float
    mass_range: tuple[float, float]
    unranged_peaks: tuple[UnrangedPeak, ...]
    n_masked_channels: int
    n_doubles: int
    pairs_off_veto: int
    pairs_searched: int

    @property
    def null_max_largest(self) -> float:
        return max(self.null_max, default=0.0)

    def cache_nbytes(self) -> int:
        return 4096 * (1 + sum(len(h.formulas) for h in self.hits))


def _masked(sparse: tuple[np.ndarray, np.ndarray], union: np.ndarray, masked_union: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx, cnt = sparse
    keep = ~masked_union[np.searchsorted(union, idx)]
    return idx[keep], cnt[keep]


def search_maps(
    maps: PairMaps,
    ranges: RrngData,
    mask_channels: Sequence[DecayChannel],
    elements: Sequence[str] | None = None,
    *,
    formula_ranges: RrngData | None = None,
    n_threads: int | None = None,
    cancel: threading.Event | None = None,
    max_hits: int = MAX_HITS,
    max_atoms: int = MAX_ATOMS,
) -> UnrangedTrackSearch:
    """The channel search on `maps` (module docstring): mask, transform, the channel statistic on
    every null sample and on the real sample, the threshold and the hits one after the other with
    their alternative formulas.

    `ranges` gives the peak lines; `formula_ranges` (default: `ranges`) the ions that count as "in
    the range file" and the default `elements` (`molecular_elements`). `mask_channels`: the known
    channels and the tracks stage A found. `max_atoms`: the largest parent searched (the study's
    10; fewer only to keep a test short). The result does not depend on `n_threads`."""
    formula_ranges = ranges if formula_ranges is None else formula_ranges
    elements = tuple(sorted(elements)) if elements is not None else tuple(molecular_elements(formula_ranges))
    grid = maps.grid
    hough = Hough(grid, n_threads, cancel)
    peaks, unranged = unranged_peaks(maps.spectrum, grid, ranges)
    mask_channels = tuple(c for c in mask_channels if not c.degenerate)
    union = np.union1d(maps.real[0], maps.control[0])
    for null in maps.nulls:
        union = np.union1d(union, null[0])
    masked_union = cell_mask(grid, ranges, union, unranged=unranged, channels=mask_channels, cancel=cancel)
    real = _masked(maps.real, union, masked_union)
    ctrl = _masked(maps.control, union, masked_union)
    channels = enumerate_channels(formula_ranges, elements, max_atoms=max_atoms, cancel=cancel)
    lines = channel_lines(hough, channels)
    s = 1.0 / maps.mixes
    HC = hough.transform(*ctrl)
    null_max = []
    for null in maps.nulls:
        _check(cancel)
        HN = hough.transform(*_masked(null, union, masked_union))
        st = channel_stats(HN, HC, s, lines, min_pairs=0.0)  # noise only: no minimum of pairs
        null_max.append(float(st.z.max()) if st.z.size else 0.0)
        del HN
    gumbel = gumbel_quantile(np.array(null_max), GUMBEL_FPR) if len(null_max) > 2 else float("nan")
    threshold = max(SIGNAL_Z, max(null_max, default=0.0), gumbel if math.isfinite(gumbel) else 0.0)
    HR = hough.transform(*real)
    first = channel_stats(HR, HC, s, lines)
    real_max = float(channel_stats(HR, HC, s, lines, min_pairs=0.0).z.max()) if channels else 0.0
    (ri, rc), (ci, cc) = real, ctrl
    rkeep, ckeep = np.ones(ri.size, bool), np.ones(ci.size, bool)
    st, groups, accepted = first, [], {}
    while len(groups) < max_hits:
        _check(cancel)
        c = int(np.argmax(st.z)) if st.z.size else 0
        if not st.z.size or st.z[c] < threshold:
            break
        accepted[c] = (float(st.z[c]), float(st.pairs[c]), float(st.expected[c]))
        on_r = rkeep & on_channel(hough, lines, c, ri)
        on_c = ckeep & on_channel(hough, lines, c, ci)
        HR -= hough.transform(ri[on_r], rc[on_r])
        HC -= hough.transform(ci[on_c], cc[on_c])
        rkeep &= ~on_r
        ckeep &= ~on_c
        new = channel_stats(HR, HC, s, lines)
        alternatives = [int(x) for x in np.flatnonzero((st.z >= threshold) & (new.z < threshold)) if x != c]
        alternatives.sort(key=lambda x: -st.z[x])
        groups.append([c, *alternatives])
        st = new
    del HR, HC
    ranged = {ion_key(ion) for ion in range_file_decay_ions(formula_ranges)[0]}
    hits = []
    for number, group in enumerate(groups, start=1):
        formulas = tuple(
            TrackFormula(
                dataclasses.replace(channels[x], number=number), float(first.z[x]), float(first.pairs[x]),
                ion_key(channels[x].parent) in ranged, ion_key(channels[x].fragment_a) in ranged, ion_key(channels[x].fragment_b) in ranged,
            )
            for x in group
        )  # fmt: skip
        hits.append(TrackStructure(number, formulas, *accepted[group[0]]))
    lo, hi = grid.lower or math.exp(grid.l0), grid.upper or math.exp(grid.l1)
    return UnrangedTrackSearch(
        tuple(hits), float(threshold), tuple(null_max), float(gumbel), real_max, len(channels), int(first.rated.sum()), elements,
        grid.F, (lo, hi), tuple(peaks), len(mask_channels), maps.n_doubles, int(maps.real[1].sum()), int(rc.sum()),
    )  # fmt: skip


def with_parent_peaks(search: UnrangedTrackSearch, m_n: np.ndarray, ranges: RrngData) -> UnrangedTrackSearch:
    """`search` with the mass spectrum at the parent's m/n of every formula (`parent_peaks`, one
    pass over `m_n` for all of them)."""
    parents = list({ion_key(f.channel.parent): f.channel.parent for h in search.hits for f in h.formulas}.values())
    if not parents:
        return search
    by_key = dict(zip(map(ion_key, parents), parent_peaks(m_n, parents, search.rel_fwhm, ranges), strict=True))
    hits = tuple(
        dataclasses.replace(h, formulas=tuple(dataclasses.replace(f, parent_peak=by_key[ion_key(f.channel.parent)]) for f in h.formulas))
        for h in search.hits
    )
    return dataclasses.replace(search, hits=hits)


def with_mirror_tests(
    search: UnrangedTrackSearch,
    m_n: np.ndarray,
    event: np.ndarray,
    mult: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    ranges: RrngData,
    *,
    window: int = CONTROL_WINDOW,
    mixes: int = CONTROL_MIXES,
    seed: int = CONTROL_SEED,
    n_threads: int | None = None,
    cancel: threading.Event | None = None,
    block_size: int | None = None,
) -> UnrangedTrackSearch:
    """`search` with the mirror test of every hit's first formula, on the doubles among the pairs
    `(i, j)` (`lime_apt.analysis.dissociation.mirror_test`: one more pass over them and their
    control). The study's own mirror test on the maps is not used: the list shows the same test as
    stage A's (decided for issue #94)."""
    if not search.hits:
        return search
    i, j = np.asarray(i), np.asarray(j)
    doubles = np.asarray(mult)[i] == 2
    mirrors = mirror_test(
        m_n, event, i[doubles], j[doubles], [h.channel for h in search.hits], ranges, search.rel_fwhm, window=window, mixes=mixes,
        seed=seed, n_threads=n_threads, cancel=cancel, block_size=block_size,
    )  # fmt: skip
    hits = tuple(dataclasses.replace(h, mirror=m) for h, m in zip(search.hits, mirrors, strict=True))
    return dataclasses.replace(search, hits=hits)


def unranged_track_search(
    m_n: np.ndarray,
    event: np.ndarray,
    mult: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    ranges: RrngData,
    rel_fwhm: float,
    mask_channels: Sequence[DecayChannel],
    mass_range: tuple[float, float],
    elements: Sequence[str] | None = None,
    *,
    formula_ranges: RrngData | None = None,
    maps: PairMaps | None = None,
    n_null: int = NULL_SAMPLES,
    window: int = CONTROL_WINDOW,
    mixes: int = CONTROL_MIXES,
    seed: int = CONTROL_SEED,
    n_threads: int | None = None,
    cancel: threading.Event | None = None,
    block_size: int | None = None,
    max_atoms: int = MAX_ATOMS,
) -> UnrangedTrackSearch:
    """Stage B from the data: `pair_maps` over `mass_range` (Da) at `rel_fwhm` (or `maps`, built
    before for the same settings), `search_maps`, the mirror test of every hit's first formula and
    the mass spectrum at every formula's parent m/n. Block-wise, can be cancelled, independent of
    the number of threads."""
    if maps is None:
        maps = pair_maps(
            m_n, event, mult, i, j, ranges, Grid.of(*mass_range, rel_fwhm), n_null=n_null, window=window, mixes=mixes, seed=seed,
            n_threads=n_threads, cancel=cancel, block_size=block_size,
        )  # fmt: skip
    search = search_maps(
        maps, ranges, mask_channels, elements, formula_ranges=formula_ranges, n_threads=n_threads, cancel=cancel, max_atoms=max_atoms
    )
    _check(cancel)
    search = with_mirror_tests(
        search, m_n, event, mult, i, j, ranges, window=window, mixes=mixes, seed=seed, n_threads=n_threads, cancel=cancel,
        block_size=block_size,
    )  # fmt: skip
    _check(cancel)
    return with_parent_peaks(search, m_n, ranges)

