"""In-flight dissociation: excess pairs on the decay tracks of each channel (issue #26).

For the channels of `lime_apt.analysis.decay_tracks` this counts, separately for the pairs of
double and of triple events, how many more real pairs than event-mixing control pairs lie on each
channel's track, at its node and at its parent end (docs/user_guide.md#saxey-excess). The method is the
study's (`tracks.py` and `profiles.py`); the classification of every
pair is the same, number for number, only found faster.

**Geometry.** Everything in ln(m/n), so one relative peak width F = FWHM/m is the same distance
everywhere. Every pair goes to the nearest isotopologue track, node and parent end over all
channels, in both orientations (x, y) and (y, x). Regions, in this order: **node** (within
`NODE_RADIUS` F of a node), **parent end** (within `PARENT_RADIUS` F of one), otherwise the
**band** (within `BAND` F of the nearest track) or the **side bands** (`SIDE_BAND`, from 1.5 to
2.5 F, as wide together as the band).

**Corrections on the band** (why: event mixing keeps every species' marginal distribution, so an
excess at a node forces a deficit along its peak lines): pairs with an ion within `VETO` F of any
range of the file are left out (the **veto**, from all ranges, also those of deselected species,
whose peaks are there all the same); the excess per alpha bin (`ALPHA_BINS` between the node and
the parent-end circle) is divided by the bin's **acceptance**, the abundance-weighted fraction of
the isotopologue tracks' centre lines outside the veto; bins below `MIN_ACCEPTANCE` are left out;
the side bands' excess is subtracted. The **naive band** is the band excess without any of that.

**Errors over events** (docs/user_guide.md#multiplicity-errors, issue #31): every control pair belongs to the event of its real
pair's own ion. The events are dealt into at most `MAX_GROUPS` groups, event number modulo G (each
event its own group in datasets with fewer events), the excess is summed per group, and the
variance of the total is G/(G-1) sum_g (S_g - mean S)^2. Interleaved, not contiguous: neighboring
events are not independent -- the PME drifts over an acquisition -- and contiguous groups would
count that drift as noise (on a chalcogenide dataset the PME error was clearly larger over contiguous groups than
per event or over interleaved ones). Counts are kept as integers per (label, group), so the
result does not depend on the block size or the number of threads.

**Memory:** real and control pairs are walked in blocks (`EventMixingControl`), each
block is classified in slices of `CLASSIFY_SLICE` pairs and dropped; per (label, group) only two
integers remain.

**Speed.** The study tested every pair against every bounding box it lies in (106 s for the
doubles of a chalcogenide dataset). Here each pair is tested only against the features of its own cell of a grid
of F x F cells, which lists every node and parent end within reach and every track that comes
within reach, and a track candidate is first tested in reciprocal coordinates, where it is a
straight segment (`decay_tracks`): a pair whose distance there exceeds R e^R cannot lie within R
in log space (|1 - e^-t| <= |t| e^|t|), so dropping it changes nothing. A vetoed pair counts only
in the naive band and is tested against tracks only out to `BAND`.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from lime_apt.analysis.decay_tracks import (
    DecayChannel,
    isotopologue_masses,
    range_file_decay_ions,
)
from lime_apt.core.number_format import format_number
from lime_apt.core.pairs import (
    CONTROL_MIXES,
    Cancelled,
    EventMixingControl,
    event_pairs,
    event_starts,
    pair_thread_count,
)
from lime_apt.io.rrng import RrngData

BAND = 1.0
SIDE_BAND = (1.5, 2.5)
NODE_RADIUS = 3.0
PARENT_RADIUS = 3.0
VETO = 1.0
ALPHA_BINS = 12
MIN_ACCEPTANCE = 0.5
# Points per alpha bin and isotopologue track for the acceptance, and of the alpha grid on which
# the bin edges (the alpha where the track leaves the node and parent-end circles) are found.
ACCEPTANCE_POINTS = 60
EDGE_GRID_POINTS = 20001
MAX_GROUPS = 1 << 14
# Cell size of the grids that list the tracks near each cell, in units of F (module docstring, "Speed").
TRACK_CELL = 2.0
CLASSIFY_SLICE = 1 << 16

# The automatic rating of a channel's corrected track excess (the study's criteria).
TRACK_LIKE = "track-like"
CONCENTRATED = "concentrated"
BORDERLINE = "borderline"
NO_SIGNAL = "no signal"
DEGENERATE = "degenerate"
SIGNAL_Z = 5.0
BORDERLINE_Z = 3.0

# Label slots per channel: band per alpha bin, side bands per alpha bin, naive band, node, parent end.
_SLOT_SIDE = ALPHA_BINS
_SLOT_NAIVE = 2 * ALPHA_BINS
_SLOT_NODE = _SLOT_NAIVE + 1
_SLOT_PARENT = _SLOT_NAIVE + 2
_SLOTS = _SLOT_NAIVE + 3


# --- geometry ------------------------------------------------------------------------------------


def log_track_point(m_a, q_a, m_b, q_b, alpha):
    """ln of the apparent m/n of both fragments at `alpha` (the study's `tracks._point`)."""
    parent, n = m_a + m_b, q_a + q_b
    x = m_a / ((m_a / parent) * n * (1 - alpha) + q_a * alpha)
    y = m_b / ((m_b / parent) * n * (1 - alpha) + q_b * alpha)
    return np.log(x), np.log(y)


def peak_intervals(ranges: RrngData, rel_fwhm: float, margin: float) -> np.ndarray:
    """Every range of `ranges`, widened by `margin` x F on both sides, in ln(m/n), sorted by
    lower bound: shape (n, 2)."""
    out = [
        (np.log(lo) - margin * rel_fwhm, np.log(hi) + margin * rel_fwhm)
        for lo, hi in zip(ranges.range_lower, ranges.range_upper, strict=True)
    ]
    return np.array(sorted(out), dtype=np.float64).reshape(-1, 2)


def in_intervals(v: np.ndarray, intervals: np.ndarray) -> np.ndarray:
    """Whether each value of `v` lies in one of the (sorted, possibly overlapping) intervals."""
    if intervals.size == 0:
        return np.zeros(np.shape(v), bool)
    k = np.searchsorted(intervals[:, 0], v, side="right") - 1
    res = np.zeros(np.shape(v), bool)
    ok = k >= 0
    res[ok] = v[ok] <= np.maximum.accumulate(intervals[:, 1])[k[ok]]
    return res


def alpha_edges(channel: DecayChannel, rel_fwhm: float, node_radius=NODE_RADIUS, parent_radius=PARENT_RADIUS,
                n_bins=ALPHA_BINS) -> np.ndarray:  # fmt: skip
    """`n_bins` + 1 alpha edges between the parent-end circle and the node circle, on the most
    abundant isotopologue track (the study's `profiles.alpha_at_distance`)."""
    i = int(np.argmax(channel.track_weight))
    m_a, m_b = channel.track_mass_a[i], channel.track_mass_b[i]
    q_a, q_b = channel.fragment_a.charge, channel.fragment_b.charge
    grid = np.linspace(0.0, 1.0, EDGE_GRID_POINTS)
    px, py = log_track_point(m_a, q_a, m_b, q_b, grid)
    d = np.hypot(px - np.log(m_a / q_a), py - np.log(m_b / q_b))
    outside = np.flatnonzero(d > node_radius * rel_fwhm)
    a_hi = grid[outside.max()] if outside.size else 0.0
    parent = np.log((m_a + m_b) / (q_a + q_b))
    d = np.hypot(px - parent, py - parent)
    outside = np.flatnonzero(d > parent_radius * rel_fwhm)
    a_lo = grid[outside.min()] if outside.size else 1.0
    return np.linspace(a_lo, a_hi, n_bins + 1)


def track_acceptance(channel: DecayChannel, edges: np.ndarray, veto: np.ndarray) -> np.ndarray:
    """Per alpha bin, the abundance-weighted fraction of the isotopologue tracks' centre lines
    outside the veto intervals (the study's `profiles.acceptance`)."""
    q_a, q_b = channel.fragment_a.charge, channel.fragment_b.charge
    acc = np.zeros(edges.size - 1)
    for b in range(acc.size):
        grid = np.linspace(edges[b], edges[b + 1], ACCEPTANCE_POINTS)
        total = 0.0
        for m_a, m_b, w in zip(channel.track_mass_a, channel.track_mass_b, channel.track_weight, strict=True):
            px, py = log_track_point(m_a, q_a, m_b, q_b, grid)
            ok = ~(in_intervals(px, veto) | in_intervals(py, veto))
            total += w * ok.mean()
        acc[b] = total
    return acc


# --- classifying pairs -----------------------------------------------------------------------------


@dataclass
class _Features:
    """Isotopologue tracks of the channels, flattened in the study's loop order: channel, then
    orientation (0: fragment a on x, 1: on y), then isotopologue. Degenerate channels have none."""

    channel: np.ndarray
    orient: np.ndarray
    m_a: np.ndarray
    q_a: np.ndarray
    m_b: np.ndarray
    q_b: np.ndarray
    nx: np.ndarray
    ny: np.ndarray
    parent: np.ndarray

    @classmethod
    def of(cls, channels: Sequence[DecayChannel]) -> _Features:
        rows = []
        for c, ch in enumerate(channels):
            if ch.degenerate:
                continue
            q_a, q_b = ch.fragment_a.charge, ch.fragment_b.charge
            for orient in (0, 1):
                for m_a, m_b in zip(ch.track_mass_a, ch.track_mass_b, strict=True):
                    parent = np.log((m_a + m_b) / (q_a + q_b))
                    rows.append((c, orient, m_a, q_a, m_b, q_b, np.log(m_a / q_a), np.log(m_b / q_b), parent))
        columns = list(zip(*rows, strict=True)) if rows else [()] * 9
        ints = (0, 1, 3, 5)
        return cls(*(np.array(col, dtype=np.int64 if k in ints else np.float64) for k, col in enumerate(columns)))

    @property
    def size(self) -> int:
        return self.m_a.size


class _Grid:
    """Cells of size `cell` in (ln x, ln y); per cell the ids of the features some sample point of
    which lies within `reach` of the cell (CSR: `start`, `feature`, ids ascending per cell)."""

    def __init__(self, xs: np.ndarray, ys: np.ndarray, ids: np.ndarray, n_feat: int, cell: float, reach: float):
        self.cell = cell
        r_cells = math.ceil(reach / cell) + 1
        self.x0 = float(xs.min()) - (r_cells + 1) * cell if xs.size else 0.0
        self.y0 = float(ys.min()) - (r_cells + 1) * cell if ys.size else 0.0
        self.nx = int((xs.max() - self.x0) / cell) + r_cells + 2 if xs.size else 1
        self.ny = int((ys.max() - self.y0) / cell) + r_cells + 2 if ys.size else 1
        gx = ((xs - self.x0) / cell).astype(np.int64)
        gy = ((ys - self.y0) / cell).astype(np.int64)
        own = np.unique((gx * self.ny + gy) * n_feat + ids)
        gx, rest = np.divmod(own // n_feat, self.ny)
        gy, fid = rest, own % n_feat
        keys = []
        for dx in range(-r_cells, r_cells + 1):
            for dy in range(-r_cells, r_cells + 1):
                if math.hypot(dx, dy) * cell <= reach:
                    keys.append(((gx + dx) * self.ny + (gy + dy)) * n_feat + fid)
        keys = np.unique(np.concatenate(keys)) if keys else np.empty(0, np.int64)
        cells = keys // n_feat
        self.feature = (keys % n_feat).astype(np.int32)
        self.start = np.searchsorted(cells, np.arange(self.nx * self.ny + 1)).astype(np.int64)

    def candidates(self, lx: np.ndarray, ly: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gx = np.floor((lx - self.x0) / self.cell).astype(np.int64)
        gy = np.floor((ly - self.y0) / self.cell).astype(np.int64)
        inside = (gx >= 0) & (gx < self.nx) & (gy >= 0) & (gy < self.ny)
        cell = np.where(inside, gx * self.ny + gy, 0)
        lo = self.start[cell]
        return lo, np.where(inside, self.start[cell + 1] - lo, 0)


def _first_of_each_point(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Indices of the first occurrence of every distinct point (x, y), ascending."""
    if x.size == 0:
        return np.empty(0, np.int64)
    _, first = np.unique(np.column_stack([x, y]), axis=0, return_index=True)
    return np.sort(first)


def _expand(lo: np.ndarray, cnt: np.ndarray):
    has = np.flatnonzero(cnt)
    c_has = cnt[has]
    total = int(c_has.sum())
    seg_start = np.cumsum(c_has) - c_has
    pos = np.arange(total) - np.repeat(seg_start, c_has) + np.repeat(lo[has], c_has)
    return has, c_has, seg_start, pos, total


def _first_min(d: np.ndarray, counts: np.ndarray, seg_start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per segment the minimum and the index of its first occurrence (the study's sequential
    `d < best` update over features in id order picks the first)."""
    mn = np.minimum.reduceat(d, seg_start)
    first = np.minimum.reduceat(np.where(d == np.repeat(mn, counts), np.arange(d.size), d.size), seg_start)
    return mn, first


class TrackClassifier:
    """Nearest node, parent end and isotopologue track of every pair, as the study's
    `tracks.nearest` finds them, wherever the result can matter: distances and channels are
    exact for every node and parent end within `node_radius`/`parent_radius` F, and for the track
    of every pair outside both within `side_outer` F (`band` F for a vetoed pair); beyond that
    the distance is inf (module docstring, "Speed")."""

    def __init__(
        self,
        channels: Sequence[DecayChannel],
        rel_fwhm: float,
        node_radius: float = NODE_RADIUS,
        parent_radius: float = PARENT_RADIUS,
        side_outer: float = SIDE_BAND[1],
        band: float = BAND,
        track_cell: float = TRACK_CELL,
    ) -> None:
        self.f = f = _Features.of(channels)
        self.F = F = float(rel_fwhm)
        self.node_radius, self.parent_radius, self.side_outer, self.band = node_radius, parent_radius, side_outer, band
        parent_m = f.m_a + f.m_b
        n = f.q_a + f.q_b
        # per-feature constants, computed exactly as the study's scalar expressions
        self._nop = n / parent_m
        self._ka = f.q_a / f.m_a - n / parent_m
        self._kb = f.q_b / f.m_b - n / parent_m
        self._ca = (f.m_a / parent_m) * n
        self._cb = (f.m_b / parent_m) * n
        # the track as a segment in reciprocal coordinates: node -> (n/M, n/M)
        self._u0, self._v0 = f.q_a / f.m_a, f.q_b / f.m_b
        self._du, self._dv = self._nop - self._u0, self._nop - self._v0
        node_x = np.where(f.orient == 1, f.ny, f.nx)
        node_y = np.where(f.orient == 1, f.nx, f.ny)
        half_diagonal = F * math.sqrt(2) / 2
        n_feat = max(f.size, 1)
        # A point shared by several features (the parent end of both orientations, a node of two
        # channels) is listed once, under the lowest id: that one would win the tie anyway.
        node_ids = _first_of_each_point(node_x, node_y)
        parent_ids = _first_of_each_point(f.parent, f.parent)
        self._node_grid = _Grid(node_x[node_ids], node_y[node_ids], node_ids, n_feat, F, node_radius * F + 2 * half_diagonal)
        self._parent_grid = _Grid(f.parent[parent_ids], f.parent[parent_ids], parent_ids, n_feat, F, parent_radius * F + 2 * half_diagonal)
        xs, ys, sid, step = self._samples()
        # Coarser cells for the tracks: far fewer cell entries to build; the prefilter drops the extra candidates.
        cell = track_cell * F
        cell_diagonal = cell * math.sqrt(2) / 2
        self._track_grid = _Grid(xs, ys, sid, n_feat, cell, side_outer * F + step / 2 + 2 * cell_diagonal)
        self._band_grid = _Grid(xs, ys, sid, n_feat, cell, band * F + step / 2 + 2 * cell_diagonal)

    def _samples(self):
        """Points along every track (in its orientation), consecutive points at most F/2 apart."""
        f, step = self.f, self.F / 2
        xs, ys, ids = [], [], []
        for k in range(f.size):
            n = 64
            while True:
                a = np.linspace(0.0, 1.0, n)
                px, py = log_track_point(f.m_a[k], f.q_a[k], f.m_b[k], f.q_b[k], a)
                gap = float(np.max(np.hypot(np.diff(px), np.diff(py))))
                if gap <= step:
                    break
                n = int(n * gap / step * 1.1) + 2
            if f.orient[k]:
                px, py = py, px
            xs.append(px)
            ys.append(py)
            ids.append(np.full(px.size, k))
        if not xs:
            return np.empty(0), np.empty(0), np.empty(0, np.int64), step
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(ids), step

    def classify(self, lx: np.ndarray, ly: np.ndarray, vetoed: np.ndarray) -> dict[str, np.ndarray]:
        """Per pair: `d_node`, `c_node`, `d_parent`, `c_parent`, `d_track`, `c_track` (channel
        index into the classifier's channel list, -1 for none) and `alpha` of the nearest track."""
        f, F = self.f, self.F
        npairs = lx.size
        out = {k: np.full(npairs, np.inf) for k in ("d_node", "d_parent", "d_track")}
        out.update({k: np.full(npairs, -1, np.int64) for k in ("c_node", "c_parent", "c_track")})
        out["alpha"] = np.full(npairs, np.nan)
        if f.size == 0:
            return out
        for key, grid in (("node", self._node_grid), ("parent", self._parent_grid)):
            lo, cnt = grid.candidates(lx, ly)
            has, c_has, seg_start, pos, total = _expand(lo, cnt)
            if total == 0:
                continue
            fid = grid.feature[pos]
            pair = np.repeat(has, c_has)
            o = f.orient[fid].astype(bool)
            X = np.where(o, ly[pair], lx[pair])
            Y = np.where(o, lx[pair], ly[pair])
            if key == "node":
                d = np.hypot(X - f.nx[fid], Y - f.ny[fid])
            else:
                pp = f.parent[fid]
                d = np.hypot(X - pp, Y - pp)
            mn, first = _first_min(d, c_has, seg_start)
            out[f"d_{key}"][has] = mn
            out[f"c_{key}"][has] = f.channel[fid[first]]
        free = (out["d_node"] > self.node_radius * F) & (out["d_parent"] > self.parent_radius * F)
        self._tracks(lx, ly, np.flatnonzero(free & ~vetoed), self._track_grid, self.side_outer * F, out)
        self._tracks(lx, ly, np.flatnonzero(free & vetoed), self._band_grid, self.band * F, out)
        return out

    def _tracks(self, lx, ly, sel, grid, reach, out) -> None:
        f = self.f
        lo, cnt = grid.candidates(lx[sel], ly[sel])
        has, c_has, _, pos, total = _expand(lo, cnt)
        if total == 0:
            return
        fid = grid.feature[pos]
        pair = sel[np.repeat(has, c_has)]
        o = f.orient[fid].astype(bool)
        X, Y = np.where(o, ly[pair], lx[pair]), np.where(o, lx[pair], ly[pair])
        # exact prefilter in reciprocal coordinates, scaled by the pair's own (u, v)
        u, v = np.exp(-X), np.exp(-Y)
        du, dv = self._du[fid] / u, self._dv[fid] / v
        wu, wv = (self._u0[fid] - u) / u, (self._v0[fid] - v) / v
        t = np.clip(-(wu * du + wv * dv) / (du * du + dv * dv), 0.0, 1.0)
        keep = np.hypot(wu + t * du, wv + t * dv) <= reach * math.exp(reach) * (1 + 1e-9)
        if not keep.any():
            return
        counts = np.bincount(np.repeat(np.arange(has.size), c_has)[keep], minlength=has.size)
        has, counts = has[counts > 0], counts[counts > 0]
        fid, X, Y = fid[keep], X[keep], Y[keep]
        d, alpha = self._nearest_on_track(X, Y, fid)
        mn, first = _first_min(d, counts, np.cumsum(counts) - counts)
        target = sel[has]
        out["d_track"][target] = mn
        out["c_track"][target] = f.channel[fid[first]]
        out["alpha"][target] = alpha[first]

    def _nearest_on_track(self, lx, ly, fid):
        """The study's `tracks.nearest_on_track` (distance and alpha of the nearest of three
        candidate points on the track), with the same floating-point operations."""
        f = self.f
        m_a, q_a, m_b, q_b = f.m_a[fid], f.q_a[fid], f.m_b[fid], f.q_b[fid]
        nop, ka, kb, ca, cb = (a[fid] for a in (self._nop, self._ka, self._kb, self._ca, self._cb))
        x, y = np.exp(lx), np.exp(ly)
        ax = np.clip((1.0 / x - nop) / ka, 0.0, 1.0)
        ay = np.clip((1.0 / y - nop) / kb, 0.0, 1.0)

        def px_of(a):
            return np.log(m_a / (ca * (1 - a) + q_a * a))

        def py_of(a):
            return np.log(m_b / (cb * (1 - a) + q_b * a))

        ly_x = py_of(ax)
        lx_y = px_of(ay)
        a2 = (ly - ly_x) ** 2
        b2 = (lx - lx_y) ** 2
        with np.errstate(invalid="ignore", divide="ignore"):
            af = np.where(a2 + b2 > 0, ax + a2 / (a2 + b2) * (ay - ax), ax)
        af = np.clip(af, 0.0, 1.0)
        candidates = (
            (ax, np.hypot(lx - px_of(ax), ly - ly_x)),
            (ay, np.hypot(lx - lx_y, ly - py_of(ay))),
            (af, np.hypot(lx - px_of(af), ly - py_of(af))),
        )
        best_d = np.full(lx.shape, np.inf)
        best_a = np.zeros(lx.shape)
        for cand, d in candidates:
            better = d < best_d
            best_d = np.where(better, d, best_d)
            best_a = np.where(better, cand, best_a)
        return best_d, best_a


# --- counting ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ExcessValue:
    """An excess (real minus scaled control pairs) and its error over events."""

    value: float
    error: float

    @property
    def z(self) -> float:
        return self.value / self.error if self.error > 0 else 0.0


@dataclass(frozen=True)
class ChannelExcess:
    """One channel's excess pairs for one multiplicity. `track` is the corrected track excess
    (veto, acceptance, side bands; summed over the `bins_used` alpha bins with enough
    acceptance), None for a degenerate channel; `net`/`net_error` per alpha bin (NaN where left
    out), `acceptance` per bin, `alpha_edges` the bin edges. `track_groups` is `track` per event
    group (length `n_groups`, groups as for its errors), for a joint error of a sum over channels
    and with the PME (`pme_without_assigned_channels`); kept only by `decay_channel_excess`, None
    elsewhere and for a degenerate channel."""

    channel: DecayChannel
    track: ExcessValue | None
    naive_band: ExcessValue
    node: ExcessValue
    parent_end: ExcessValue
    alpha_edges: np.ndarray = field(repr=False)
    acceptance: np.ndarray = field(repr=False)
    net: np.ndarray = field(repr=False)
    net_error: np.ndarray = field(repr=False)
    rating: str = NO_SIGNAL
    track_groups: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def bins_used(self) -> int:
        return int(np.count_nonzero(np.isfinite(self.net)))


@dataclass(frozen=True)
class MultiplicityExcess:
    """The channels' excess for the pairs of events of one multiplicity, with the bookkeeping of
    the control: `n_real_pairs` used (their event has a partner), `n_control_pairs`, `scale`
    (expected = scale x control), events left out for want of a partner, and `n_groups`."""

    multiplicity: int
    channels: tuple[ChannelExcess, ...]
    n_real_pairs: int
    n_control_pairs: int
    scale: float
    n_events_without_partner: int
    n_groups: int


@dataclass(frozen=True)
class DecayChannelExcess:
    """`decay_channel_excess` for every multiplicity asked for, with its parameters."""

    rel_fwhm: float
    results: tuple[MultiplicityExcess, ...]
    window: int
    mixes: int
    seed: int

    def of(self, multiplicity: int) -> MultiplicityExcess | None:
        return next((r for r in self.results if r.multiplicity == multiplicity), None)

    def cache_nbytes(self) -> int:
        """Size of the arrays of every channel (for `ResultCache`)."""
        names = ("alpha_edges", "acceptance", "net", "net_error", "track_groups")
        return sum(
            int(getattr(c, name).nbytes) for r in self.results for c in r.channels for name in names if getattr(c, name) is not None
        )


def rate(track: ExcessValue | None, net: np.ndarray, net_error: np.ndarray) -> str:
    """The rating of a corrected track excess, after the study's criteria: "track-like" (at least
    `SIGNAL_Z` sigma, and still at least `BORDERLINE_Z` sigma without its largest alpha bin, i.e.
    spread along the track), "concentrated" (at least `SIGNAL_Z` sigma, but not without that one
    bin -- e.g. all of it at a parent end shared with another channel), "borderline" (`BORDERLINE_Z`
    to `SIGNAL_Z` sigma), "no signal"; "degenerate" without a track. The error without the largest
    bin is the bins' errors added in quadrature."""
    if track is None:
        return DEGENERATE
    z = track.z
    if z >= SIGNAL_Z:
        ok = np.isfinite(net)
        largest = int(np.argmax(np.where(ok, net, -np.inf)))
        rest = ok.copy()
        rest[largest] = False
        rest_value = float(np.sum(net[rest]))
        rest_error = math.sqrt(float(np.sum(net_error[rest] ** 2)))
        if rest_error > 0 and rest_value / rest_error >= BORDERLINE_Z:
            return TRACK_LIKE
        return CONCENTRATED
    if z >= BORDERLINE_Z:
        return BORDERLINE
    return NO_SIGNAL


class _GroupCounts:
    """Integer counts of real and control pairs per (label, event group), kept sparse."""

    def __init__(self) -> None:
        self.keys = np.empty(0, np.int64)
        self.real = np.empty(0, np.int64)
        self.control = np.empty(0, np.int64)

    def add(self, keys: np.ndarray, counts: np.ndarray, real: bool) -> None:
        if keys.size == 0:
            return
        merged, inverse = np.unique(np.concatenate([self.keys, keys]), return_inverse=True)
        n_old = self.keys.size
        r = np.zeros(merged.size, np.int64)
        c = np.zeros(merged.size, np.int64)
        # both parts are unique keys, so plain fancy indexing adds every count once
        r[inverse[:n_old]] = self.real
        c[inverse[:n_old]] = self.control
        (r if real else c)[inverse[n_old:]] += counts
        self.keys, self.real, self.control = merged, r, c


def _sum_and_error(groups: np.ndarray, values: np.ndarray, n_groups: int) -> ExcessValue:
    """Total of per-group values and its error G/(G-1) sum_g (S_g - mean S)^2 (docs/user_guide.md#multiplicity-errors); groups not
    listed hold 0. `groups` may repeat: values of the same group are added first."""
    if values.size == 0:
        return ExcessValue(0.0, 0.0)
    _, inverse = np.unique(groups, return_inverse=True)
    per_group = np.bincount(inverse, weights=values)
    total = float(per_group.sum())
    if n_groups < 2:
        return ExcessValue(total, 0.0)
    squares = float(np.sum(per_group**2)) - total**2 / n_groups
    return ExcessValue(total, math.sqrt(max(squares, 0.0) * n_groups / (n_groups - 1)))


def _thread_count(n_pairs: int, block: int) -> int:
    from lime_apt.core.threads import thread_count

    # classification temporaries of a slice plus the block's masses, logs, groups and labels
    per_thread = 160 * min(block, max(n_pairs, 1))
    return thread_count(per_thread, n_blocks=-(-n_pairs // block), purpose="decay channel excess")


def _multiplicity_excess(
    m_n, event, i, j, channels, classifier, veto, rel_fwhm, multiplicity, window, mixes, seed,
    n_threads, cancel, block_size, max_groups, null_samples=0, keep_groups=False,
) -> tuple[MultiplicityExcess, tuple[MultiplicityExcess, ...]]:  # fmt: skip
    n_events = int(event[-1]) + 1 if event.size else 0
    n_groups = max(1, min(n_events, max_groups))
    rng = np.random.default_rng(seed)
    blocks = {} if block_size is None else {"block_size": block_size}
    control = EventMixingControl(event, i, j, window, rng, cancel=cancel, **blocks)
    threads = n_threads if n_threads is not None else _thread_count(i.size, control.block_size)
    F = rel_fwhm
    edges = [alpha_edges(ch, F) if not ch.degenerate else None for ch in channels]
    edge_rows = np.array([e if e is not None else np.full(ALPHA_BINS + 1, np.nan) for e in edges]).reshape(-1, ALPHA_BINS + 1)
    # A track too short to leave both circles has descending edges: no pair falls in a bin.
    ascending = edge_rows[:, 0] < edge_rows[:, -1]

    def labels(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        x = m_n[a].astype(np.float64)
        y = m_n[b].astype(np.float64)
        ok = (x > 0) & (y > 0)
        lx, ly = np.log(x[ok]), np.log(y[ok])
        group = event[a[ok]].astype(np.int64) % n_groups
        vetoed = in_intervals(lx, veto) | in_intervals(ly, veto)
        keys = []
        for s in range(0, lx.size, CLASSIFY_SLICE):
            sl = slice(s, s + CLASSIFY_SLICE)
            r = classifier.classify(lx[sl], ly[sl], vetoed[sl])
            node = r["d_node"] <= NODE_RADIUS * F
            par = (r["d_parent"] <= PARENT_RADIUS * F) & ~node
            free = ~node & ~par
            d, c = r["d_track"], r["c_track"]
            band = free & (d <= BAND * F)
            side = free & (d > SIDE_BAND[0] * F) & (d <= SIDE_BAND[1] * F)
            cc = np.maximum(c, 0)
            bins = np.full(c.size, -1)
            on = (band | side) & ~vetoed[sl]
            if on.any():
                rows = edge_rows[cc[on]]
                al = r["alpha"][on]
                bins[on] = np.sum(rows <= al[:, None], axis=1) - 1  # edges[b] <= alpha < edges[b + 1]
            in_bin = on & (bins >= 0) & (bins < ALPHA_BINS) & (ascending[cc] if ascending.size else False)
            key = np.full(c.size, -1, np.int64)
            key[band & in_bin] = cc[band & in_bin] * _SLOTS + bins[band & in_bin]
            key[side & in_bin] = cc[side & in_bin] * _SLOTS + _SLOT_SIDE + bins[side & in_bin]
            key[node] = r["c_node"][node] * _SLOTS + _SLOT_NODE
            key[par] = r["c_parent"][par] * _SLOTS + _SLOT_PARENT
            naive = np.where(band, cc * _SLOTS + _SLOT_NAIVE, -1)
            g = group[sl]
            for k in (key, naive):
                use = k >= 0
                keys.append(k[use] * n_groups + g[use])
        found = np.concatenate(keys) if keys else np.empty(0, np.int64)
        unique, counts = np.unique(found, return_counts=True)
        return unique, counts, a.size

    counts = _GroupCounts()
    for unique, n, _ in control.count_real(labels, threads):
        counts.add(unique, n, real=True)
    n_control = 0
    per_mix: list[tuple[_GroupCounts, int]] = []
    for mix in control.count_mixes(labels, mixes, threads):
        mix_counts = _GroupCounts() if null_samples else None
        mix_size = 0
        for unique, n, size in mix:
            counts.add(unique, n, real=False)
            if mix_counts is not None:
                mix_counts.add(unique, n, real=False)
            mix_size += size
        n_control += mix_size
        if mix_counts is not None and len(per_mix) < null_samples:
            per_mix.append((mix_counts, mix_size))
    scale = control.n_real / n_control if n_control else 0.0
    acceptance: dict[int, np.ndarray] = {}
    results = _channel_results(counts.keys, counts.real, counts.control, scale, channels, edges, veto, n_groups, acceptance, keep_groups)
    main = MultiplicityExcess(multiplicity, results, control.n_real, n_control, scale, control.n_without_partner, n_groups)
    nulls = []
    for sample, size in per_mix:
        # one mix as the "real" sample, all the others as its control: nothing in it is correlated
        others = _GroupCounts()
        others.add(counts.keys, counts.control, real=False)
        others.add(sample.keys, -sample.control, real=False)
        keys, pseudo, rest = _aligned(sample, others)
        scale_k = size / (n_control - size) if n_control > size else 0.0
        nulls.append(MultiplicityExcess(
            multiplicity, _channel_results(keys, pseudo, rest, scale_k, channels, edges, veto, n_groups, acceptance),
            size, n_control - size, scale_k, control.n_without_partner, n_groups,
        ))  # fmt: skip
    return main, tuple(nulls)


def _aligned(a: _GroupCounts, b: _GroupCounts) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The control counts of `a` and of `b` on the union of their keys."""
    keys = np.union1d(a.keys, b.keys)
    first = np.zeros(keys.size, np.int64)
    second = np.zeros(keys.size, np.int64)
    first[np.searchsorted(keys, a.keys)] = a.control
    second[np.searchsorted(keys, b.keys)] = b.control
    return keys, first, second


def _channel_results(keys, real, control, scale, channels, edges, veto, n_groups, acceptance, keep_groups=False) -> tuple[ChannelExcess, ...]:
    """Per channel the excess of the counts per (label, group): `real - scale * control`; with
    `keep_groups` also the track excess per group (`ChannelExcess.track_groups`)."""
    label, group = np.divmod(keys, n_groups)
    weight = real - scale * control
    channel_of, slot = np.divmod(label, _SLOTS)
    results = []
    for c, ch in enumerate(channels):
        mine = channel_of == c

        def value(s, mine=mine):
            m = mine & (slot == s)
            return _sum_and_error(group[m], weight[m], n_groups)

        naive, node, parent = value(_SLOT_NAIVE), value(_SLOT_NODE), value(_SLOT_PARENT)
        if ch.degenerate:
            empty = np.full(ALPHA_BINS, np.nan)
            results.append(ChannelExcess(ch, None, naive, node, parent, np.full(ALPHA_BINS + 1, np.nan), empty, empty, empty, DEGENERATE))
            continue
        if c not in acceptance:
            acceptance[c] = track_acceptance(ch, edges[c], veto)
        acc = acceptance[c]
        net = np.full(ALPHA_BINS, np.nan)
        net_err = np.full(ALPHA_BINS, np.nan)
        track_groups, track_values = [], []
        for b in range(ALPHA_BINS):
            if acc[b] < MIN_ACCEPTANCE:
                continue
            mb = mine & (slot == b)
            ms = mine & (slot == _SLOT_SIDE + b)
            g = np.concatenate([group[mb], group[ms]])
            v = np.concatenate([weight[mb], -weight[ms]]) / acc[b]
            excess = _sum_and_error(g, v, n_groups)
            net[b], net_err[b] = excess.value, excess.error
            track_groups.append(g)
            track_values.append(v)
        all_groups = np.concatenate(track_groups) if track_groups else np.empty(0, np.int64)
        all_values = np.concatenate(track_values) if track_values else np.empty(0)
        track = _sum_and_error(all_groups, all_values, n_groups)
        per_group = np.bincount(all_groups, weights=all_values, minlength=n_groups) if keep_groups else None
        results.append(ChannelExcess(ch, track, naive, node, parent, edges[c], acc, net, net_err, rate(track, net, net_err), per_group))
    return tuple(results)


def decay_channel_excess(
    m_n: np.ndarray,
    event: np.ndarray,
    mult: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    channels: Sequence[DecayChannel],
    ranges: RrngData,
    rel_fwhm: float,
    multiplicities: Sequence[int] = (2, 3),
    *,
    window: int = 100,
    mixes: int = CONTROL_MIXES,
    seed: int = 0,
    n_threads: int | None = None,
    cancel: threading.Event | None = None,
    block_size: int | None = None,
    max_groups: int = MAX_GROUPS,
) -> DecayChannelExcess:
    """Excess pairs of every channel (module docstring), for the pairs `(i, j)` (e.g. all of
    `event_pairs`) of the events of each multiplicity in `multiplicities` separately.

    `channels` are the channels to count (`decay_tracks.decay_channels(...).channels`); every
    pair goes to the nearest of them. `ranges` gives the peak-line veto: all its ranges -- pass
    the full range file, not the species selection. `rel_fwhm` is F = FWHM/m.

    The control is the event mixing of `EventMixingControl` (`window`, `mixes`) with
    `numpy.random.default_rng(seed)`, drawn for each multiplicity on its own -- the study's
    stream, so its numbers are reproduced; it is not the stream of the Saxey significance, which
    draws over all pairs at once. `n_threads` (None: from the free memory), `block_size` (None:
    `CONTROL_BLOCK`) and `max_groups` change nothing but speed, memory and, for `max_groups`, the
    grouping of the errors. `cancel`: a set `threading.Event` raises `Cancelled` at the next block.
    """
    event = np.asarray(event)
    mult = np.asarray(mult)
    i = np.asarray(i)
    j = np.asarray(j)
    if rel_fwhm <= 0:
        raise ValueError("rel_fwhm must be > 0")
    channels = tuple(channels)
    classifier = TrackClassifier(channels, rel_fwhm)
    veto = peak_intervals(ranges, rel_fwhm, VETO)
    results = []
    for m in multiplicities:
        selected = mult[i] == m
        main, _ = _multiplicity_excess(
            m_n, event, i[selected], j[selected], channels, classifier, veto, float(rel_fwhm), int(m), window,
            mixes, seed, n_threads, cancel, block_size, max_groups, keep_groups=True,
        )  # fmt: skip
        results.append(main)
        del selected
    return DecayChannelExcess(float(rel_fwhm), tuple(results), window, mixes, seed)


# --- tracks whose parent is not in the range file (issue #26, part 2, stage A) ---------------------

NULL_SAMPLES = 3
# The screening pass of the search uses only each channel's dominant isotopologue tracks (at least
# this share of its most abundant one); every candidate it gives `SHORTLIST_Z` or more is then
# counted exactly. No limit on their number (issue #101): on a dataset of 122 million ions a limit
# of 15 left out most of the channels found. The exact pass keeps two integers per (label, event
# group), so its memory grows with the candidates passed on, not with the dataset: on that dataset
# about 1.6 times the peak memory and run time of the limit of 15 (issue #94).
SCREEN_ABUNDANCE = 0.25
SHORTLIST_Z = 3.0
MIN_CANDIDATE_PAIRS = 60  # three times the method's floor of about 20 pairs per channel
MAX_CANDIDATE_CHARGE = 3


def candidate_channels(ranges: RrngData, known: Sequence[DecayChannel] = (), max_charge: int = MAX_CANDIDATE_CHARGE) -> tuple[DecayChannel, ...]:
    """Channels whose two fragments are ions of `ranges` but whose parent is not: every pair of
    ions A^qa+, B^qb+ of the range file (A with itself included) makes the parent (A+B)^(qa+qb)+ by
    mass and charge conservation -- no free parameter. Left out: parents that are ions of the range
    file (their channels are the known ones), parents above `max_charge`, degenerate channels and
    channels in `known`. Numbered from 1 by the parent's m/n."""
    from lime_apt.analysis.decay_tracks import (
        DecayIon,
        canonical_composition,
        make_channel,
    )

    ions, _ = range_file_decay_ions(ranges)
    known_keys = {(c.parent, c.fragment_a, c.fragment_b) for c in known}
    ordered = sorted(ions, key=lambda ion: (ion.mass_to_charge, ion._sort_label))
    found = []
    for k, a in enumerate(ordered):
        for b in ordered[k:]:
            n = a.charge + b.charge
            if n > max_charge:
                continue
            parent = DecayIon(canonical_composition(a.composition + b.composition), n)
            if parent in ions:
                continue
            channel = make_channel(0, parent, a, b)
            if channel.degenerate or (channel.parent, channel.fragment_a, channel.fragment_b) in known_keys:
                continue
            found.append(channel)
    found.sort(key=lambda c: (c.parent.mass_to_charge, c.label))
    import dataclasses

    return tuple(dataclasses.replace(c, number=k) for k, c in enumerate(found, start=1))


@dataclass(frozen=True)
class ParentPeak:
    """Ions in the mass spectrum at a parent's m/n (`parent_peaks`): `counts` in the window over its
    isotopologue lines, `background` from the side bands (as wide together as the window), the
    excess with its Poisson error, whether the window touches a range of the file (`on_range`: then
    the ions of that range are counted, the excess says nothing about the parent), whether a side
    band does (`band_on_range`: the background is then too high), and whether the background is
    `uneven`: the two side bands differ by more than three times their error, a slope or a peak in
    one of them, so the excess means little."""

    window: tuple[float, float]
    counts: int
    background: int
    on_range: bool
    below: int = 0
    above: int = 0
    band_on_range: bool = False

    @property
    def uneven(self) -> bool:
        return abs(self.below - self.above) > 3 * math.sqrt(self.below + self.above) if self.below + self.above else False

    @property
    def excess(self) -> float:
        return float(self.counts - self.background)

    @property
    def error(self) -> float:
        return math.sqrt(self.counts + self.background)

    @property
    def z(self) -> float:
        return self.excess / self.error if self.error > 0 else 0.0


PARENT_LINE_ABUNDANCE = 0.1


def parent_peak_windows(parent, rel_fwhm: float) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """The window over a parent's isotopologue lines at its charge (at least `PARENT_LINE_ABUNDANCE`
    of the most abundant), from 1 FWHM below the lowest to 1 FWHM above the highest, and the two side
    bands 1 FWHM beyond it, each half as wide as the window."""
    lines = [m / parent.charge for m, _ in isotopologue_masses(parent.composition, min_relative=PARENT_LINE_ABUNDANCE)]
    lo = min(lines) * (1 - rel_fwhm)
    hi = max(lines) * (1 + rel_fwhm)
    width = hi - lo
    below = (lo - rel_fwhm * lo - width / 2, lo - rel_fwhm * lo)
    above = (hi + rel_fwhm * hi, hi + rel_fwhm * hi + width / 2)
    return (lo, hi), below, above


def parent_peaks(m_n: np.ndarray, parents: Sequence, rel_fwhm: float, ranges: RrngData | None = None,
                 block: int = 1 << 23) -> list[ParentPeak]:  # fmt: skip
    """`ParentPeak` of every parent (a `DecayIon`), counted in one pass over `m_n`: is there a peak in
    the mass spectrum where the parent itself would land, undissociated?"""
    windows = [parent_peak_windows(p, rel_fwhm) for p in parents]
    edges = np.unique(np.array([x for w in windows for band in w for x in band], dtype=np.float64))
    counts = np.zeros(edges.size + 1, np.int64)
    for start in range(0, m_n.size, block):
        chunk = np.asarray(m_n[start : start + block], dtype=np.float64)
        counts += np.bincount(np.searchsorted(edges, chunk, side="right"), minlength=edges.size + 1)
    cumulative = np.concatenate([[0], np.cumsum(counts)])

    def n_in(lo: float, hi: float) -> int:
        # ions with lo <= m/n < hi: bins between the two edges
        a = int(np.searchsorted(edges, lo)) + 1
        b = int(np.searchsorted(edges, hi)) + 1
        return int(cumulative[b] - cumulative[a])

    def touches(lo: float, hi: float) -> bool:
        return ranges is not None and bool(np.any((ranges.range_lower < hi) & (ranges.range_upper > lo)))

    out = []
    for window, below, above in windows:
        n_below, n_above = n_in(*below), n_in(*above)
        out.append(ParentPeak(
            window, n_in(*window), n_below + n_above, touches(*window), n_below, n_above, touches(*below) or touches(*above),
        ))  # fmt: skip
    return out


@dataclass(frozen=True)
class CandidateTrack:
    """One candidate channel: its excess on the doubles (as `decay_channel_excess` gives it, with the
    known channels competing for every pair), its track significance in each null sample, whether it
    counts as found, the mass spectrum at its parent's m/n, and the mirror test (`mirror_test`; None
    for a track too short for it)."""

    excess: ChannelExcess
    null_z: tuple[float, ...]
    found: bool
    parent_peak: ParentPeak | None = None
    mirror: MirrorTest | None = None

    @property
    def channel(self) -> DecayChannel:
        return self.excess.channel


@dataclass(frozen=True)
class CandidateSearch:
    """`candidate_track_search`: every candidate that has a track to evaluate, most significant first;
    `threshold` the significance a found one needs, from `null_z_max`, the largest track significance
    of any candidate in the null samples."""

    candidates: tuple[CandidateTrack, ...]
    threshold: float
    null_z_max: float
    rel_fwhm: float
    n_real_pairs: int
    null_samples: int
    n_candidates: int = 0

    @property
    def found(self) -> tuple[CandidateTrack, ...]:
        return tuple(c for c in self.candidates if c.found)


def candidate_track_search(
    m_n: np.ndarray,
    event: np.ndarray,
    mult: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    known: Sequence[DecayChannel],
    candidates: Sequence[DecayChannel],
    ranges: RrngData,
    rel_fwhm: float,
    *,
    null_samples: int = NULL_SAMPLES,
    window: int = 100,
    mixes: int = CONTROL_MIXES,
    seed: int = 0,
    n_threads: int | None = None,
    cancel: threading.Event | None = None,
    block_size: int | None = None,
    max_groups: int = MAX_GROUPS,
) -> CandidateSearch:
    """Stage A of part 2 (docs/user_guide.md#saxey-parent-outside): the excess on the tracks of `candidates`
    (`candidate_channels`), counted on the doubles exactly as in `decay_channel_excess`, with the
    `known` channels competing for every pair. "Significant" is measured, not assumed: the same is
    counted in `null_samples` pseudo-real samples -- one control mix as the real pairs, the other
    mixes as its control, nothing correlated in it -- and a candidate is found if its track excess
    reaches the larger of `SIGNAL_Z` and the largest null significance of any candidate plus one,
    is rated track-like, and holds at least `MIN_CANDIDATE_PAIRS` pairs.

    In two passes, for speed: all candidates screened with their dominant isotopologue tracks
    (`SCREEN_ABUNDANCE`; the null significances of this pass cover every candidate, so the
    look-elsewhere effect is in the threshold), then every one with a screening significance of at
    least `SHORTLIST_Z` counted exactly, however many (issue #101). `candidates` holds those that have
    a track. Each of those also gets its `mirror_test` (one more pass over the doubles and their
    control). The result does not depend on `n_threads` or `block_size` (integer counts per label and
    event group)."""
    event = np.asarray(event)
    mult = np.asarray(mult)
    i = np.asarray(i)
    j = np.asarray(j)
    if rel_fwhm <= 0:
        raise ValueError("rel_fwhm must be > 0")
    known, candidates = tuple(known), tuple(candidates)
    veto = peak_intervals(ranges, rel_fwhm, VETO)
    selected = mult[i] == 2
    im, jm = i[selected], j[selected]
    del selected
    common = (window, mixes, seed, n_threads, cancel, block_size, max_groups)

    def count(channels):
        classifier = TrackClassifier(channels, rel_fwhm)
        w, mx, sd, nt, cn, bs, mg = common
        return _multiplicity_excess(
            m_n, event, im, jm, channels, classifier, veto, float(rel_fwhm), 2, w, mx, sd, nt, cn, bs, mg,
            null_samples=max(int(null_samples), 0),
        )  # fmt: skip

    # 1. screening: every candidate, each channel with its dominant isotopologue tracks only
    screen_main, screen_nulls = count(tuple(_dominant_tracks(c) for c in known + candidates))
    first = len(known)
    screen = screen_main.channels[first:]
    null_max = max((n.channels[first + k].track.z for n in screen_nulls for k in range(len(candidates))
                    if n.channels[first + k].track is not None), default=0.0)  # fmt: skip
    ranked = sorted(
        (k for k, row in enumerate(screen) if row.track is not None and row.bins_used and row.track.z >= SHORTLIST_Z),
        key=lambda k: -screen[k].track.z,
    )
    # 2. the shortlist exactly, with all tracks and the known channels competing
    shortlist = tuple(candidates[k] for k in sorted(ranked))
    out = []
    n_real = screen_main.n_real_pairs
    if shortlist:
        main, nulls = count(known + shortlist)
        n_real = main.n_real_pairs
        for k, row in enumerate(main.channels[first:]):
            z = tuple(n.channels[first + k].track.z for n in nulls if n.channels[first + k].track is not None)
            null_max = max([null_max, *z])
            out.append((row, z))
    threshold = max(SIGNAL_Z, null_max + 1.0)
    tracks = [
        CandidateTrack(row, z, row.track is not None and row.track.z >= threshold and row.rating == TRACK_LIKE
                       and row.track.value >= MIN_CANDIDATE_PAIRS)
        for row, z in out
        if row.track is not None and row.bins_used
    ]  # fmt: skip
    import dataclasses

    peaks = parent_peaks(m_n, [t.channel.parent for t in tracks], rel_fwhm, ranges)
    w, mx, sd, nt, cn, bs, _ = common
    mirrors = mirror_test(m_n, event, im, jm, [t.channel for t in tracks], ranges, rel_fwhm, window=w, mixes=mx, seed=sd,
                          n_threads=nt, cancel=cn, block_size=bs)  # fmt: skip
    tracks = [dataclasses.replace(t, parent_peak=pk, mirror=mt) for t, pk, mt in zip(tracks, peaks, mirrors, strict=True)]
    tracks.sort(key=lambda c: -c.excess.track.z)
    return CandidateSearch(tuple(tracks), threshold, null_max, float(rel_fwhm), n_real, len(screen_nulls), len(candidates))


def _dominant_tracks(channel: DecayChannel) -> DecayChannel:
    """`channel` with only its isotopologue tracks of at least `SCREEN_ABUNDANCE` of the most
    abundant one (weights renormalised)."""
    import dataclasses

    keep = channel.track_weight >= SCREEN_ABUNDANCE * channel.track_weight.max()
    w = channel.track_weight[keep]
    return dataclasses.replace(channel, track_mass_a=channel.track_mass_a[keep], track_mass_b=channel.track_mass_b[keep], track_weight=w / w.sum())


# --- the mirror test: the exact track against its mirror image (issue #101) -----------------------
#
# The study's `27_sector_shape.py` (issue #95, H), number for number: within the sector S (below) of
# the doubles, the excess within `MIRROR_BAND` F of a channel's exact track (its most abundant
# isotopologue) is compared with the excess within `MIRROR_BAND` F of the track mirrored across the
# straight line in ln(m/n) between its two ends -- the same distance from that line on the other
# side, the opposite curvature. Only the parts of the two curves more than `MIRROR_CLEARANCE` F apart
# count, and only outside `MIRROR_END_RADIUS` F around the node and the parent end. A hint, not a
# criterion: on a dense map the mirror band often lies on other tracks.

MIRROR_BAND = 1.0
MIRROR_CLEARANCE = 2.0
MIRROR_END_RADIUS = 3.0
MIRROR_MIN_LENGTH = 12.0  # F between node and parent end; shorter tracks are not tested
MIRROR_GROUPS = 4096  # the study's event groups of the errors (event number modulo this)
_MIRROR_THIN = 3000  # the study's thinning of the other curve when the separated parts are found


@dataclass(frozen=True)
class MirrorTest:
    """`mirror_test` of one channel: excess pairs (real minus scaled control) in the band of the
    exact track and in the band of its mirror image, their difference (each with its error over
    events; the difference's from the per-group differences, so the two bands' shared events are
    accounted for), and the share of the exact track more than `MIRROR_CLEARANCE` F from the mirror
    image (the part that is compared)."""

    exact: ExcessValue
    mirror: ExcessValue
    difference: ExcessValue
    separated: float


def mirror_curves(channel: DecayChannel, rel_fwhm: float) -> tuple[np.ndarray, np.ndarray, float] | None:
    """(exact, mirror, separated): sample points (ln of the lighter, ln of the heavier m/n) of the
    channel's exact track and of its mirror image that are compared -- outside the end circles and
    more than `MIRROR_CLEARANCE` F from the other curve --, and the share of the exact track's points
    kept. None for a track shorter than `MIRROR_MIN_LENGTH` F (the study's `curves` and its loop)."""
    F = float(rel_fwhm)
    k = int(np.argmax(channel.track_weight))
    m_a, m_b = channel.track_mass_a[k], channel.track_mass_b[k]
    q_a, q_b = channel.fragment_a.charge, channel.fragment_b.charge
    node = np.array([m_a / q_a, m_b / q_b])
    parent = (m_a + m_b) / (q_a + q_b)
    length = np.hypot(*(np.log(node) - np.log(parent)))
    if length < MIRROR_MIN_LENGTH * F:
        return None
    n = int(np.clip(np.ceil(length / (0.2 * F)), 200, 20000))
    alpha = np.linspace(0.0, 1.0, n)
    exact = np.stack(log_track_point(m_a, q_a, m_b, q_b, alpha), axis=1)
    p0, p1 = exact[0], exact[-1]
    d = (p1 - p0) / np.hypot(*(p1 - p0))
    rel = exact - p0
    along = rel @ d
    mirror = p0 + 2 * np.outer(along, d) - rel
    kept = []
    for c in (exact, mirror):
        c = np.sort(c, axis=1)  # (lighter, heavier)
        r = MIRROR_END_RADIUS * F
        ok = (np.hypot(*(c - np.sort(p0)).T) > r) & (np.hypot(*(c - np.sort(p1)).T) > r)
        kept.append(c[ok])
    exact, mirror = kept
    e_far = exact[~_within(exact, mirror[:: max(mirror.shape[0] // _MIRROR_THIN, 1)], MIRROR_CLEARANCE * F)]
    m_far = mirror[~_within(mirror, exact[:: max(exact.shape[0] // _MIRROR_THIN, 1)], MIRROR_CLEARANCE * F)]
    return e_far, m_far, float(e_far.shape[0] / max(exact.shape[0], 1))


def _within(points: np.ndarray, targets: np.ndarray, reach: float) -> np.ndarray:
    """Per point (rows of `points`, 2 columns): does a target lie within `reach` (Euclidean)? The
    study's brute-force `near`, decided by the same comparison, but each point is tested only
    against the targets in the 3 x 3 cells around it of a grid of cells a little wider than `reach`."""
    out = np.zeros(points.shape[0], bool)
    if not targets.shape[0] or not points.shape[0]:
        return out
    cell = reach * 1.001  # wider than reach: a target within reach is at most one cell off, rounding included
    origin = targets.min(axis=0)
    tc = np.floor((targets - origin) / cell).astype(np.int64)
    nx, ny = int(tc[:, 0].max()) + 3, int(tc[:, 1].max()) + 3
    key = (tc[:, 0] + 1) * ny + (tc[:, 1] + 1)
    order = np.argsort(key, kind="stable")
    skey, sx, sy = key[order], targets[order, 0], targets[order, 1]
    pc = np.floor((points - origin) / cell)
    cand = np.flatnonzero((pc[:, 0] >= -1) & (pc[:, 0] <= nx - 2) & (pc[:, 1] >= -1) & (pc[:, 1] <= ny - 2))
    if not cand.size:
        return out
    px, py = pc[cand, 0].astype(np.int64) + 1, pc[cand, 1].astype(np.int64) + 1
    hit = np.zeros(cand.size, bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cx, cy = px + dx, py + dy
            q = np.flatnonzero((cx >= 0) & (cx < nx) & (cy >= 0) & (cy < ny) & ~hit)
            if not q.size:
                continue
            k = cx[q] * ny + cy[q]
            lo = np.searchsorted(skey, k, side="left")
            cnt = np.searchsorted(skey, k, side="right") - lo
            has, c_has, _, pos, total = _expand(lo, cnt)
            if not total:
                continue
            owner = np.repeat(q[has], c_has)
            p = points[cand[owner]]
            near = np.hypot(p[:, 0] - sx[pos], p[:, 1] - sy[pos]) <= reach
            hit[owner[near]] = True
    out[cand[hit]] = True
    return out


def mirror_test(
    m_n: np.ndarray,
    event: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    channels: Sequence[DecayChannel],
    ranges: RrngData,
    rel_fwhm: float,
    *,
    window: int = 100,
    mixes: int = CONTROL_MIXES,
    seed: int = 0,
    n_threads: int | None = None,
    cancel: threading.Event | None = None,
    block_size: int | None = None,
) -> tuple[MirrorTest | None, ...]:
    """The mirror test of every channel (see above), on the pairs `(i, j)` -- the doubles, as in the
    study -- against the event-mixing control (`window`, `mixes`, `numpy.random.default_rng(seed)`).
    Each channel on its own (a pair may count for several), the pairs of the sector S only (both ions
    off the peak lines, one above and one below its nearest, `IonClassifier`). None for a channel
    without a track long enough. Counts are integers per (channel, curve, event group), so the result
    does not depend on `n_threads` or `block_size`; `cancel` raises `Cancelled` at the next block."""
    event = np.asarray(event)
    i = np.asarray(i)
    j = np.asarray(j)
    channels = tuple(channels)
    F = float(rel_fwhm)
    curves = [None if ch.degenerate else mirror_curves(ch, F) for ch in channels]
    used = [k for k, c in enumerate(curves) if c is not None]
    out: list[MirrorTest | None] = [None] * len(channels)
    if not used:
        return tuple(out)
    classifier = IonClassifier(ranges, F)
    sector = PAIR_REGIONS["sector"]
    n_groups = MIRROR_GROUPS
    reach = MIRROR_BAND * F
    boxes = []
    for k in used:
        e, m, _ = curves[k]
        both = np.concatenate([e, m])
        if both.shape[0]:
            boxes.append((k, both.min(axis=0) - reach, both.max(axis=0) + reach))

    def labels(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        x = m_n[a].astype(np.float64)
        y = m_n[b].astype(np.float64)
        ok = (x > 0) & (y > 0)
        lo, hi = np.log(np.minimum(x[ok], y[ok])), np.log(np.maximum(x[ok], y[ok]))
        s = sector[classifier.of_log(lo), classifier.of_log(hi)]
        u, v = lo[s], hi[s]
        g = event[a[ok][s]].astype(np.int64) % n_groups
        uv = np.stack([u, v], axis=1)
        keys = []
        for k, low, high in boxes:
            box = np.flatnonzero((u >= low[0]) & (u <= high[0]) & (v >= low[1]) & (v <= high[1]))
            if not box.size:
                continue
            for curve in (0, 1):
                near = box[_within(uv[box], curves[k][curve], reach)]
                keys.append((k * 2 + curve) * n_groups + g[near])
        found = np.concatenate(keys) if keys else np.empty(0, np.int64)
        unique, counts = np.unique(found, return_counts=True)
        return unique, counts, a.size

    counts = _GroupCounts()
    n_real = n_control = 0
    if i.size:
        rng = np.random.default_rng(seed)
        blocks = {} if block_size is None else {"block_size": block_size}
        control = EventMixingControl(event, i, j, window, rng, cancel=cancel, **blocks)
        threads = n_threads if n_threads is not None else _thread_count(i.size, control.block_size)
        for unique, n, _ in control.count_real(labels, threads):
            counts.add(unique, n, real=True)
        for mix in control.count_mixes(labels, mixes, threads):
            for unique, n, size in mix:
                counts.add(unique, n, real=False)
                n_control += size
        n_real = control.n_real
    scale = n_real / n_control if n_control else 0.0
    dense = np.zeros(2 * len(channels) * n_groups)
    dense[counts.keys] = counts.real - scale * counts.control
    per_group = dense.reshape(len(channels), 2, n_groups)
    for k in used:
        e, m = per_group[k]
        out[k] = MirrorTest(_dense_sum_and_error(e), _dense_sum_and_error(m), _dense_sum_and_error(e - m), curves[k][2])
    return tuple(out)


def _dense_sum_and_error(per_group: np.ndarray) -> ExcessValue:
    """Total and error G/(G-1) sum_g (S_g - mean S)^2 of per-group values (docs/user_guide.md#multiplicity-errors)."""
    total = float(per_group.sum())
    g = per_group.size
    if g < 2:
        return ExcessValue(total, 0.0)
    return ExcessValue(total, float(np.sqrt(g / (g - 1) * np.sum((per_group - per_group.mean()) ** 2))))


# --- the sector estimate: excess off the peaks by direction, for every multiplicity (issues #26, #95) --
#
# Every ion gets one class from its ln(m/n) alone; a pair's label is (class of its lighter ion,
# class of its heavier ion); every region is a set of labels (`PAIR_REGIONS`). The method and the
# numbers are those of the sector study (issue #95, not published; docs/user_guide.md#saxey-sector).

VETOED, UP_NEAR, UP_FAR, DOWN_NEAR, DOWN_FAR, LOW_NEAR, LOW_FAR, HIGH_NEAR, HIGH_FAR, INVALID = range(10)
ION_CLASS_NAMES = ("vetoed", "up near", "up far", "down near", "down far", "low near", "low far", "high near", "high far", "invalid")
N_ION_CLASSES = 10
N_PAIR_LABELS = N_ION_CLASSES * N_ION_CLASSES
# Event groups of the sector sums' errors (event number modulo this, as docs/user_guide.md#multiplicity-errors): fewer than
# `MAX_GROUPS`, because the sums are kept per (group, multiplicity class, label).
SECTOR_GROUPS = 4096
# Multiplicities 2 ... MAX_CLASS_MULTIPLICITY are one class each, everything above is one class.
MAX_CLASS_MULTIPLICITY = 12
N_MULTIPLICITY_CLASSES = MAX_CLASS_MULTIPLICITY
# A multiplicity class counts only if at least this share of its events has a partner in the control.
MIN_PARTNER_SHARE = 0.5


def multiplicity_class_label(k: int) -> str:
    """Name of the multiplicity class `k` (0: doubles): "2" ... "12", ">12"."""
    return f"{k + 2}" if k < N_MULTIPLICITY_CLASSES - 1 else f">{MAX_CLASS_MULTIPLICITY}"


def _multiplicity_class(m: np.ndarray) -> np.ndarray:
    return np.clip(m.astype(np.int64), 2, MAX_CLASS_MULTIPLICITY + 1) - 2


def peak_positions(ranges: RrngData) -> np.ndarray:
    """ln(m/n) of the isotopologues (>= 5 % of their ion's largest) of every ion of `ranges` that
    lie in that ion's own ranges: the peak lines, whose crossings a pair's direction is taken from
    (the study's `14`)."""
    ions, _ = range_file_decay_ions(ranges)
    points = []
    for ion, idx in ions.items():
        for mass, _ in isotopologue_masses(ion.composition, min_relative=0.05):
            mz = mass / ion.charge
            if any(ranges.range_lower[k] <= mz <= ranges.range_upper[k] for k in idx):
                points.append(np.log(mz))
    return np.unique(np.round(np.array(points, dtype=np.float64), 5))


class IonClassifier:
    """The class of an ion from its ln(m/n), in units of F = `rel_fwhm`: **vetoed** (within `VETO`
    F of a range), otherwise its direction from the nearest peak line (`peak_positions`: **up**
    above it, **down** below) and its zone (**near**: within `NODE_RADIUS` F of a range, else
    **far**). Ions below the lowest or above the highest peak line are **low** and **high**: no
    peak crossing brackets them, so "lighter than the nearest peak" is no measurement there. An
    ion without a positive m/n is **invalid**. Without any peak line every ion that is not vetoed
    is low."""

    def __init__(self, ranges: RrngData, rel_fwhm: float) -> None:
        self.rel_fwhm = float(rel_fwhm)
        self.veto = peak_intervals(ranges, rel_fwhm, VETO)
        self.node = peak_intervals(ranges, rel_fwhm, NODE_RADIUS)
        self.points = peak_positions(ranges)

    def of_log(self, v: np.ndarray) -> np.ndarray:
        """Classes (uint8) of the values `v` = ln(m/n)."""
        v = np.asarray(v, dtype=np.float64)
        p = self.points
        near = in_intervals(v, self.node)
        if p.size:
            k = np.searchsorted(p, v)
            below = p[np.clip(k, 1, p.size - 1) - 1]
            above = p[np.clip(k, 0, p.size - 1)]
            nearest = np.where(np.abs(v - below) < np.abs(v - above), below, above)
            cls = np.where(v > nearest, UP_FAR, DOWN_FAR)
            cls = np.where(v < p[0], LOW_FAR, cls)
            cls = np.where(v > p[-1], HIGH_FAR, cls)
        else:
            cls = np.full(v.shape, LOW_FAR)
        cls = cls - near  # the "near" class of each direction is one below its "far" class
        cls[in_intervals(v, self.veto)] = VETOED
        return cls.astype(np.uint8)

    def of_mass(self, m_n: np.ndarray, chunk: int = 1 << 22, cancel: threading.Event | None = None) -> np.ndarray:
        """Classes (uint8) of the ions with m/n `m_n`, computed in chunks (one byte per ion stays)."""
        out = np.empty(m_n.size, np.uint8)
        for start in range(0, m_n.size, chunk):
            if cancel is not None and cancel.is_set():
                raise Cancelled
            x = np.asarray(m_n[start : start + chunk], dtype=np.float64)
            ok = x > 0
            c = np.full(x.size, INVALID, np.uint8)
            c[ok] = self.of_log(np.log(x[ok]))
            out[start : start + chunk] = c
        return out


def _pair_regions() -> dict[str, np.ndarray]:
    c = np.arange(N_ION_CLASSES)
    valid = (c != VETOED) & (c != INVALID)
    near = np.isin(c, (UP_NEAR, DOWN_NEAR, LOW_NEAR, HIGH_NEAR))
    up = np.isin(c, (UP_NEAR, UP_FAR, HIGH_NEAR, HIGH_FAR))  # above the nearest peak line
    down = np.isin(c, (DOWN_NEAR, DOWN_FAR, LOW_NEAR, LOW_FAR))
    inside = np.isin(c, (UP_NEAR, UP_FAR, DOWN_NEAR, DOWN_FAR))
    o = np.logical_and.outer
    off_peaks = o(valid, valid) & ~o(near, near)
    span = o(inside, inside)
    toward = off_peaks & span & o(up, down)
    apart = off_peaks & span & o(down, up)
    sector = toward | apart
    return {
        "off peaks": off_peaks,
        "sector": sector,
        "toward": toward,
        "apart": apart,
        "outside span": off_peaks & (o(up, down) | o(down, up)) & ~sector,
        "both up": off_peaks & o(up, up),
        "both down": off_peaks & o(down, down),
    }


# Sets of pair labels as boolean arrays [class of the lighter ion, class of the heavier ion]:
# **off peaks** (the region of #26: neither ion vetoed, not both near), split without overlap into
# the **sector** S (both ions inside the span of the peak lines, one up and one down; itself
# **toward**: the lighter ion up, the heavier down, and **apart**: the other way round), **outside
# span** (one up, one down, but an ion below the lowest or above the highest peak line), **both up**
# and **both down**.
PAIR_REGIONS = _pair_regions()
DIRECTIONS = ("sector", "both up", "both down", "outside span")
_SECTOR_EITHER = (PAIR_REGIONS["sector"] | PAIR_REGIONS["sector"].T).astype(np.float64)


def _group_error(per_group: np.ndarray) -> np.ndarray:
    """Error of the sum over the first axis: G/(G-1) sum_g (S_g - mean S)^2 (docs/user_guide.md#multiplicity-errors)."""
    g = per_group.shape[0]
    if g < 2:
        return np.zeros(per_group.shape[1:])
    d = per_group - per_group.mean(axis=0, keepdims=True)
    return np.sqrt(g / (g - 1) * np.sum(d**2, axis=0))


@dataclass(frozen=True, eq=False)
class OffPeakExcess:
    """`off_peak_excess`: the pairs of every multiplicity by event group, multiplicity class and
    pair label, real and control (docs/user_guide.md#saxey-sector). All integers: `real` and `control` (the
    control summed over its `mixes` mixes) of shape (groups, multiplicity classes, labels);
    `events` and `events_with_partner` (events with a partner in the control: the ones whose pairs
    are counted) per multiplicity class; `ion_classes` the ions by multiplicity (rows: 1, 2 ...
    `MAX_CLASS_MULTIPLICITY`, above) and ion class; `ions_per_group` and `multi_ions_per_group` the
    ions and the ions of multiple events per group. Multiplicity class k holds the events of k + 2
    ions, the last one all larger events (`multiplicity_class_label`)."""

    rel_fwhm: float
    real: np.ndarray = field(repr=False)
    control: np.ndarray = field(repr=False)
    events: np.ndarray = field(repr=False)
    events_with_partner: np.ndarray = field(repr=False)
    ion_classes: np.ndarray = field(repr=False)
    ions_per_group: np.ndarray = field(repr=False)
    multi_ions_per_group: np.ndarray = field(repr=False)
    mixes: int = CONTROL_MIXES
    window: int = 100
    seed: int = 0
    _sums: dict = field(default_factory=dict, repr=False)  # excess per region, once summed

    @property
    def n_groups(self) -> int:
        return int(self.real.shape[0])

    def excess_groups(self, region: str = "sector") -> np.ndarray:
        """Excess (real minus control per mix) in a region of `PAIR_REGIONS`, per (group,
        multiplicity class). Summed once per region and kept."""
        if region not in self._sums:
            r = PAIR_REGIONS[region].ravel()
            self._sums[region] = self.real[:, :, r].sum(axis=2) - self.control[:, :, r].sum(axis=2) / self.mixes
        return self._sums[region]

    def excess(self, region: str = "sector") -> tuple[np.ndarray, np.ndarray]:
        """(excess, its error over the event groups) per multiplicity class."""
        per_group = self.excess_groups(region)
        return per_group.sum(axis=0), _group_error(per_group)

    def value(self, region: str, multiplicity_class: int) -> ExcessValue:
        """The excess of one multiplicity class in a region."""
        excess, error = self.excess(region)
        return ExcessValue(float(excess[multiplicity_class]), float(error[multiplicity_class]))

    def share(self, region: str, multiplicity_class: int) -> float | None:
        """The share of a region's excess in the excess off the peaks of one multiplicity class
        (None unless that is positive)."""
        off_peaks = self.value("off peaks", multiplicity_class).value
        return self.value(region, multiplicity_class).value / off_peaks if off_peaks > 0 else None

    def pool(self) -> np.ndarray:
        """Share of every ion class among the ions of each multiplicity class (rows as `events`)."""
        c = self.ion_classes[1:].astype(np.float64)
        return c / np.maximum(c.sum(axis=1, keepdims=True), 1)

    def mean_multiplicity(self) -> np.ndarray:
        """Ions per event of each multiplicity class (k + 2; the mean in the last class)."""
        ions = self.ion_classes[1:].sum(axis=1)
        nominal = np.arange(N_MULTIPLICITY_CLASSES) + 2.0
        return np.where(self.events > 0, ions / np.maximum(self.events, 1), nominal)

    def cache_nbytes(self) -> int:
        """Size of the arrays (for `ResultCache`)."""
        return sum(int(v.nbytes) for v in vars(self).values() if isinstance(v, np.ndarray))


def _per_group(event: np.ndarray, mult: np.ndarray, n_groups: int, chunk: int = 1 << 22) -> tuple[np.ndarray, np.ndarray]:
    """(ions, ions of multiple events) per event group (event number modulo `n_groups`), in chunks."""
    ions = np.zeros(n_groups, np.int64)
    multi = np.zeros(n_groups, np.int64)
    for start in range(0, event.size, chunk):
        group = np.asarray(event[start : start + chunk]).astype(np.int64) % n_groups
        ions += np.bincount(group, minlength=n_groups)
        multi += np.bincount(group[np.asarray(mult[start : start + chunk]) > 1], minlength=n_groups)
    return ions, multi


def off_peak_excess(
    m_n: np.ndarray,
    event: np.ndarray,
    mult: np.ndarray,
    ranges: RrngData,
    rel_fwhm: float,
    *,
    window: int = 100,
    mixes: int = CONTROL_MIXES,
    seed: int = 0,
    n_threads: int | None = None,
    cancel: threading.Event | None = None,
    block_size: int | None = None,
    max_groups: int = SECTOR_GROUPS,
) -> OffPeakExcess:
    """The pairs of the events of every multiplicity, real and control, per (event group,
    multiplicity class, pair label) (docs/user_guide.md#saxey-sector; the study's `sector.count_pairs`).
    `ranges`: all ranges of the file; `rel_fwhm`: F = FWHM/m.

    The control is the event mixing of `EventMixingControl` (`window`, `mixes`), which pairs an
    event with another of the same multiplicity. Doubles and triples each go through a control of
    their own, all larger events through one together, each with `numpy.random.default_rng(seed)`
    -- the study's streams, so its numbers are reproduced. The pairs of one pass are built here
    (`event_pairs`) and dropped after it. Counts are integers and are added in block order, so the
    result does not depend on `n_threads` (None: from the free memory) or `block_size`; memory
    does not grow with `mixes`. `cancel`: a set `threading.Event` raises `Cancelled` at the next
    block. Per ion one byte (its class) is kept while counting."""
    event = np.asarray(event)
    mult = np.asarray(mult)
    if rel_fwhm <= 0:
        raise ValueError("rel_fwhm must be > 0")
    cls = IonClassifier(ranges, rel_fwhm).of_mass(m_n, cancel=cancel)
    n_events = int(event[-1]) + 1 if event.size else 0
    n_groups = max(1, min(n_events, max_groups))
    n_mult, n_label = N_MULTIPLICITY_CLASSES, N_PAIR_LABELS
    size = n_groups * n_mult * n_label

    def count(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        first = m_n[a] <= m_n[b]
        ca, cb = cls[a].astype(np.int64), cls[b].astype(np.int64)
        label = np.where(first, ca * N_ION_CLASSES + cb, cb * N_ION_CLASSES + ca)
        key = ((event[a].astype(np.int64) % n_groups) * n_mult + _multiplicity_class(mult[a])) * n_label + label
        return np.bincount(key, minlength=size)

    starts, _ = event_starts(event)
    event_mult = mult[starts].astype(np.int64)
    real = np.zeros(size, np.int64)
    control_sum = np.zeros(size, np.int64)
    has_partner = np.zeros(event_mult.size, bool)
    top = int(event_mult.max()) if event_mult.size else 0
    passes = [(lo, hi) for lo, hi in ((2, 2), (3, 3), (4, None)) if top >= lo]
    blocks = {} if block_size is None else {"block_size": block_size}
    for lo, hi in passes:
        if cancel is not None and cancel.is_set():
            raise Cancelled
        i, j = event_pairs(mult, event, lo, hi)
        if not i.size:
            continue
        control = EventMixingControl(event, i, j, window, np.random.default_rng(seed), cancel=cancel, **blocks)
        in_pass = (event_mult >= lo) if hi is None else (event_mult >= lo) & (event_mult <= hi)
        has_partner |= control.events_with_partner() & in_pass
        threads = n_threads if n_threads is not None else pair_thread_count(
            i.size, control.block_size, result_bytes=8 * size, purpose="dissociation sector"
        )  # fmt: skip
        for counted in control.count_real(count, threads):
            real += counted
        for mix in control.count_mixes(count, mixes, threads):
            for counted in mix:
                control_sum += counted
        del i, j, control
    shape = (n_groups, n_mult, n_label)
    dtype = np.int32 if max(int(real.max(initial=0)), int(control_sum.max(initial=0))) < 2**31 else np.int64
    events = np.bincount(_multiplicity_class(event_mult[event_mult >= 2]), minlength=n_mult)
    events_with_partner = np.bincount(_multiplicity_class(event_mult[has_partner]), minlength=n_mult)
    rows = MAX_CLASS_MULTIPLICITY + 2
    ion_classes = np.zeros(rows * N_ION_CLASSES, np.int64)
    chunk = 1 << 22
    for start in range(0, mult.size, chunk):
        m = np.clip(np.asarray(mult[start : start + chunk]).astype(np.int64), 1, MAX_CLASS_MULTIPLICITY + 1)
        ion_classes += np.bincount(m * N_ION_CLASSES + cls[start : start + chunk], minlength=rows * N_ION_CLASSES)
    ions_g, multi_g = _per_group(event, mult, n_groups)
    result = OffPeakExcess(
        float(rel_fwhm), real.reshape(shape).astype(dtype), control_sum.reshape(shape).astype(dtype), events,
        events_with_partner, ion_classes.reshape(rows, N_ION_CLASSES)[1:], ions_g, multi_g, max(mixes, 1), window, seed,
    )  # fmt: skip
    for region in PAIR_REGIONS:  # summed here, not later on the caller's (GUI) thread
        result.excess_groups(region)
    return result


@dataclass(frozen=True)
class TrackAcceptance:
    """Acceptance of the sector for random two-body tracks that start at peak crossings
    (`random_track_acceptance`): `central`, the mean over the `n_tracks` tracks of the share of a
    track's points in the sector; the shares of all track points by direction (`toward` and `apart`
    make up the sector; `both_up`, `both_down`: points seen from a foreign peak line); `off_peak`,
    the mean share off the peak lines and node zones (the region of #26); `fragments`, the share of
    every ion class among the fragments at the track points (for `solve_decays`); `mass_range`,
    the m/q range the fragments were drawn from."""

    central: float
    n_tracks: int
    mass_range: tuple[float, float]
    fragments: tuple[float, ...]
    off_peak: float
    toward: float
    apart: float
    both_up: float
    both_down: float


RANDOM_TRACKS = 3000
RANDOM_TRACK_SEED = 29


def random_track_acceptance(
    ranges: RrngData, rel_fwhm: float, mass_range: tuple[float, float], n_tracks: int = RANDOM_TRACKS,
    seed: int = RANDOM_TRACK_SEED,
) -> TrackAcceptance:  # fmt: skip
    """The study's `sector.sector_acceptance`: per track two charges in {1, 2} and two fragment
    m/q log-uniform in `mass_range`, each moved to the nearest peak line inside that range (a
    direction is taken from peak crossings, so a track must start at one); pairs that are then
    nearly degenerate (|ln(x_a/x_b)| < 0.05) are skipped; of 200 points at alpha 0.05 ... 0.95 the
    share in the sector. Raises `ValueError` without a peak line in `mass_range`."""
    classifier = IonClassifier(ranges, rel_fwhm)
    rng = np.random.default_rng(seed)
    lo, hi = np.log(mass_range[0]), np.log(mass_range[1])
    alpha = np.linspace(0.05, 0.95, 200)
    p = classifier.points
    inside = p[(p >= lo) & (p <= hi)]
    if not inside.size:
        raise ValueError("no peak line of a ranged ion in the mass range of the random tracks: the sector needs peak crossings")
    regions = PAIR_REGIONS
    off_peak, sector, lighter, heavier = [], [], [], []
    for _ in range(n_tracks):
        q_a, q_b = rng.integers(1, 3, 2)
        l_a, l_b = (inside[np.argmin(np.abs(inside - v))] for v in rng.uniform(lo, hi, 2))
        if abs(l_a - l_b) < 0.05:
            continue
        x_a, x_b = np.exp(l_a), np.exp(l_b)
        px, py = log_track_point(x_a * q_a, q_a, x_b * q_b, q_b, alpha)
        c_l = classifier.of_log(np.minimum(px, py)).astype(np.int64)
        c_h = classifier.of_log(np.maximum(px, py)).astype(np.int64)
        off_peak.append(regions["off peaks"][c_l, c_h].mean())
        sector.append(regions["sector"][c_l, c_h].mean())
        lighter.append(c_l)
        heavier.append(c_h)
    if not sector:
        raise ValueError("no random track between two different peak lines: the sector needs peak crossings")
    c_l, c_h = np.array(lighter), np.array(heavier)
    fragments = np.bincount(np.stack([c_l, c_h], axis=2).ravel(), minlength=N_ION_CLASSES).astype(np.float64)
    fragments /= fragments.sum()
    return TrackAcceptance(
        float(np.mean(sector)), len(sector), (float(mass_range[0]), float(mass_range[1])), tuple(float(f) for f in fragments),
        float(np.mean(off_peak)), *(float(np.mean(regions[name][c_l, c_h])) for name in ("toward", "apart", "both up", "both down")),
    )  # fmt: skip


def acceptance_mass_range(ranges: RrngData, channels: Sequence[DecayChannel]) -> tuple[float, float]:
    """The default m/q range of the random tracks: from the lowest to the highest m/n of the
    channels' fragments and of the molecular ions of `ranges` made of the channels' elements only
    (for a chalcogenide dataset from Sb 2+ to Sb4Te3+; a minor TiO 2+ is left out); without channels, the whole
    range file."""
    if not channels:
        return float(np.min(ranges.range_lower)), float(np.max(ranges.range_upper))
    elements = {e for ch in channels for e, _ in ch.parent.composition}
    ions, _ = range_file_decay_ions(ranges)
    values = [ion.mass_to_charge for ion in ions if ion.n_atoms > 1 and {e for e, _ in ion.composition} <= elements]
    for ch in channels:
        values += [ch.fragment_a.mass_to_charge, ch.fragment_b.mass_to_charge]
    return float(min(values)), float(max(values))


@dataclass(frozen=True)
class DecayEstimate:
    """`solve_decays`: the decays in the counted events of one multiplicity class, the gain per
    decay they were solved with (`gain` = excess / decays), the share of the class's ions that are
    fragments (`phi`), the pairs per decay the control takes back (`taken_back` = acceptance -
    gain), whether there is a solution, and `saturation`: the excess over the largest excess any
    number of decays gives (near 1 the decays are no longer determined, above 1 there is none)."""

    decays: float
    gain: float
    phi: float
    taken_back: float
    solved: bool
    saturation: float = 0.0


def solve_decays(
    excess: float, acceptance: float, m: float, n_events: float, pool: np.ndarray, fragments: np.ndarray, kappa: float = 1.0
) -> DecayEstimate:
    """The decays D behind a sector excess E of the events of one multiplicity, from E = D g(D)
    (docs/user_guide.md#saxey-sector; the study's `sector.solve_decays`). A decay puts `acceptance` pairs
    into the sector, but the control, which keeps every ion's own mass, takes part back: its pairs
    are drawn from the ions of the same multiplicity, fragments included. With phi = 2 D / (m N)
    the share of fragments among the `n_events` x `m` ions, f the class shares of a fragment
    (`fragments`), s those of the other ions (`pool` = (1 - phi) s + phi f) and B(p, q) the
    probability that an ion from p and one from q form a sector pair,

        g = A - 2 (1 - phi) B(f, s) - phi B(f, f) + (1 - phi) B(s, s)
              - (1 - kappa) (m - 2) phi [B(f, f) - 2 B(f, s) + B(s, s)].

    `kappa` says how much more often than at chance an event with a decay holds a second one: 1
    for decays independent of each other, 0 if two never share an event (true for doubles and
    triples, where a second decay has no room). D g(D) rises and falls again -- a class full of
    decays has them in its control as well --, so the smaller root is returned, with `saturation`
    as the warning. An excess of zero or less is divided by g(0)."""

    def b(p, q):
        return float(p @ _SECTOR_EITHER @ q)

    pool = np.asarray(pool, dtype=np.float64)
    fragments = np.asarray(fragments, dtype=np.float64)

    def gain(d: float) -> tuple[float, float]:
        phi = min(max(2 * d / (m * n_events), 0.0), 0.999) if n_events > 0 else 0.0
        s = np.clip(pool - phi * fragments, 0.0, None)
        s = s / s.sum() if s.sum() > 0 else pool
        f0, ff, s0 = b(fragments, s), b(fragments, fragments), b(s, s)
        back = 2 * (1 - phi) * f0 + phi * ff - (1 - phi) * s0 + (1 - kappa) * (m - 2) * phi * (ff - 2 * f0 + s0)
        return acceptance - back, phi

    g0, _ = gain(0.0)
    if excess <= 0 or n_events <= 0:
        return DecayEstimate(excess / g0 if g0 > 0 else float("nan"), g0, 0.0, acceptance - g0, g0 > 0)
    lo, hi = 0.0, m * n_events / 2
    grid = np.linspace(lo, hi, 2001)[1:]
    values = np.array([d * gain(d)[0] for d in grid])
    saturation = float(excess / values.max()) if values.max() > 0 else float("inf")
    above = np.flatnonzero(values >= excess)
    if not above.size:  # the excess is larger than any number of decays explains
        return DecayEstimate(float("nan"), float("nan"), float("nan"), float("nan"), False, saturation)
    hi = grid[above[0]]
    lo = grid[above[0] - 1] if above[0] else 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mid * gain(mid)[0] < excess:
            lo = mid
        else:
            hi = mid
    d = 0.5 * (lo + hi)
    g, phi = gain(d)
    return DecayEstimate(d, g, phi, acceptance - g, True, saturation)


# --- the PME without in-flight dissociation ----------------------------------------------------------


@dataclass(frozen=True)
class MultiplicityDecays:
    """One multiplicity class in `pme_without_dissociation`: its events and those with a partner
    in the control, its sector excess, and -- if `counted` -- the decays taken out (scaled up to
    the events without a partner) with their error over the event groups, the gain per decay they
    were divided by, the fragments' share of the class's ions `phi` and the `saturation`
    (`solve_decays`; NaN without the control's take-back). Not counted: `reason` says why."""

    label: str
    events: int
    events_with_partner: int
    excess: ExcessValue
    counted: bool
    decays: float = 0.0
    decays_err: float = 0.0
    gain: float = float("nan")
    phi: float = float("nan")
    saturation: float = float("nan")
    reason: str = ""


@dataclass(frozen=True)
class PmeWithoutDissociation:
    """PME' = (M - 2 D_2 - sum_{m>=3} D_m) / (T - sum_m D_m) (docs/user_guide.md#multiplicity-dissociation): `removed` the
    decays taken out per multiplicity and `removed_err` their errors over the event groups,
    `pme_err` over the same groups, jointly with them; `acceptance` the acceptance the excess was
    divided by (1: none). With an efficiency, `corrected` is the efficiency-corrected PME of the
    event counts after every decay is moved down by one multiplicity, with its errors. `classes`:
    the multiplicity classes of `pme_without_dissociation` (empty for the assigned channels), the
    ones left out among them (`excluded`)."""

    acceptance: float
    pme: float
    pme_err: float
    removed: dict
    efficiency: float | None = None
    corrected: float | None = None
    corrected_err: float | None = None
    corrected_err_efficiency: float | None = None
    corrected_err_statistical: float | None = None
    removed_err: dict = field(default_factory=dict)
    classes: tuple[MultiplicityDecays, ...] = ()

    @property
    def excluded(self) -> tuple[MultiplicityDecays, ...]:
        return tuple(c for c in self.classes if not c.counted)


def pme_without_dissociation(
    mult: np.ndarray, event: np.ndarray, excess: OffPeakExcess, acceptance: TrackAcceptance | None, *,
    max_multiplicity: int | None = 3, take_back: bool = True, min_partner_share: float = MIN_PARTNER_SHARE,
    efficiency: float | None = None, efficiency_err: float = 0.0, n_max: int | None = None,
) -> PmeWithoutDissociation:  # fmt: skip
    """PME' with the decays behind the sector excess (`off_peak_excess`) taken out, for the
    multiplicities up to `max_multiplicity` (None: all).

    Per multiplicity class the decays are the sector excess divided by the gain per decay: with
    `take_back` the root of `solve_decays` (acceptance `acceptance.central`, minus what the control
    takes back; at most one decay per event for doubles and triples, kappa = 0, decays independent
    of each other from four ions on, kappa = 1), without it the acceptance alone, and with
    `acceptance` None nothing (the excess itself; `take_back` must then be False). They are scaled
    up to the class's events without a partner in the control. A class is left out, and listed
    with the reason (`PmeWithoutDissociation.excluded`), if less than `min_partner_share` of its
    events have a partner or if `solve_decays` has no solution there.

    Taken out before the efficiency correction: a decayed double is a single event (multi-hit
    ions -2, ions -1), a decay in a larger event one ion less (-1, -1), and an event of m ions
    moves to m - 1 (the decays of the class above `MAX_CLASS_MULTIPLICITY` are split over its
    multiplicities by their event counts). From four ions on the number of decays depends on the
    model (independent decays; several decays per event from about six ions on make it too
    high). `n_max` as for `correct_multiplicity_for_efficiency`. The error is over the event
    groups of `excess`, PME and decays together (the linearised residual per group, the gain
    taken as exact); the uncertainty of the acceptance is not in it."""
    if acceptance is None and take_back:
        raise ValueError("the control's take-back needs the acceptance")
    a = 1.0 if acceptance is None else float(acceptance.central)
    if not a > 0:
        raise ValueError("acceptance must be > 0")
    mult = np.asarray(mult)
    event = np.asarray(event)
    per_group = excess.excess_groups("sector")
    total, error = per_group.sum(axis=0), _group_error(per_group)
    pool, mean_m = excess.pool(), excess.mean_multiplicity()
    fragments = None if acceptance is None else np.asarray(acceptance.fragments)
    classes = []
    decays: dict[int, np.ndarray] = {}
    last = N_MULTIPLICITY_CLASSES - 1
    for k in range(N_MULTIPLICITY_CLASSES):
        n, used = int(excess.events[k]), int(excess.events_with_partner[k])
        if n == 0 or (max_multiplicity is not None and k + 2 > max_multiplicity):
            continue
        label = multiplicity_class_label(k)
        value = ExcessValue(float(total[k]), float(error[k]))
        if used == 0 or used < min_partner_share * n:
            if used:
                reason = f"only {format_number(used, grouped=True)} of its {format_number(n, grouped=True)} events have a partner in the control"
            else:
                reason = f"none of its {format_number(n, grouped=True)} events has a partner in the control" if n > 1 else "its one event has no partner in the control"
            classes.append(MultiplicityDecays(label, n, used, value, False, reason=reason))
            continue
        gain, phi, saturation = a, float("nan"), float("nan")
        if take_back:
            estimate = solve_decays(total[k], a, mean_m[k], used, pool[k], fragments, 0.0 if k <= 1 else 1.0)
            if not (estimate.solved and estimate.gain > 0):
                reason = "no solution: its excess is larger than any number of decays explains"
                classes.append(MultiplicityDecays(label, n, used, value, False, saturation=estimate.saturation, reason=reason))
                continue
            gain, phi, saturation = estimate.gain, estimate.phi, estimate.saturation
        factor = n / used / gain
        classes.append(MultiplicityDecays(
            label, n, used, value, True, float(total[k] * factor), float(error[k] * factor), float(gain), float(phi), float(saturation),
        ))  # fmt: skip
        d = per_group[:, k] * factor
        if k < last:
            decays[k + 2] = d
        else:  # split over the multiplicities of the class by their event counts
            starts, _ = event_starts(event)
            sizes = np.bincount(mult[starts].astype(np.int64))
            for m in np.flatnonzero(sizes[MAX_CLASS_MULTIPLICITY + 1 :]) + MAX_CLASS_MULTIPLICITY + 1:
                decays[int(m)] = d * (sizes[m] / n)
    result = _pme_without_decays(
        mult, event, decays, excess.n_groups, a, efficiency, efficiency_err, n_max,
        (excess.ions_per_group.astype(np.float64), excess.multi_ions_per_group.astype(np.float64)),
    )  # fmt: skip
    import dataclasses

    return dataclasses.replace(result, classes=tuple(classes))


def assigned_channels(excess: DecayChannelExcess) -> tuple[int, ...]:
    """Numbers of the channels rated track-like in the doubles: the study's assigned channels, whose track excess counts as decays in the doubles and,
    the same channels, in the triples (`pme_without_assigned_channels`). Empty without doubles."""
    doubles = excess.of(2)
    if doubles is None:
        return ()
    return tuple(c.channel.number for c in doubles.channels if c.rating == TRACK_LIKE)


def pme_without_assigned_channels(
    mult: np.ndarray, event: np.ndarray, excess: DecayChannelExcess, numbers: Sequence[int],
    efficiency: float | None = None, efficiency_err: float = 0.0, n_max: int | None = None,
) -> PmeWithoutDissociation:  # fmt: skip
    """PME' as `pme_without_dissociation`, with the corrected track excess (`ChannelExcess.track`:
    peak-line veto, acceptance per step, side bands) of the channels `numbers` (e.g.
    `assigned_channels(excess)`) taken out as decays: their sum over the doubles as decayed
    doubles, over the triples as decayed triples. Nothing is divided by a further acceptance
    (`acceptance` is 1): steps the veto hides are left out, not extrapolated. The error is over the
    event groups of `excess`, the channels and the PME together. `excess` must come from
    `decay_channel_excess` for these `mult`, `event` (it keeps the per-group sums)."""
    wanted = set(numbers)
    n_groups = None
    sums = {}
    for m in (2, 3):
        res = excess.of(m)
        if res is None:
            continue
        if n_groups is not None and res.n_groups != n_groups:
            raise ValueError("the multiplicities' results have different event groups")
        n_groups = res.n_groups
        total = np.zeros(n_groups)
        for c in res.channels:
            if c.channel.number not in wanted or c.track is None:
                continue
            if c.track_groups is None:
                raise ValueError("the result keeps no per-group track excess (not from decay_channel_excess)")
            total += c.track_groups
        sums[m] = total
    n_groups = n_groups or 1
    zeros = np.zeros(n_groups)
    decays = {2: sums.get(2, zeros), 3: sums.get(3, zeros)}
    return _pme_without_decays(mult, event, decays, n_groups, 1.0, efficiency, efficiency_err, n_max)


def pme_nothing_taken_out(
    mult: np.ndarray, event: np.ndarray, efficiency: float | None = None, efficiency_err: float = 0.0,
    n_max: int | None = None, n_groups: int = MAX_GROUPS,
) -> PmeWithoutDissociation:  # fmt: skip
    """The observed PME as a `PmeWithoutDissociation` with no decay taken out: its error over the
    event groups (event number modulo `n_groups`, as `decay_channel_excess`), and with an efficiency
    the corrected PME, as for the other variants. What the tile "PME without in-flight
    dissociation" shows when the range file has no decay channel."""
    zeros = np.zeros(n_groups)
    return _pme_without_decays(mult, event, {2: zeros, 3: zeros}, n_groups, 1.0, efficiency, efficiency_err, n_max)


def _pme_without_decays(mult, event, decays, n_groups, acceptance, efficiency, efficiency_err, n_max, per_group=None) -> PmeWithoutDissociation:
    """PME' for `decays`, the decays per event group (event number modulo `n_groups`) by the
    multiplicity m of the events they are taken out of, as `pme_without_dissociation` describes
    it. `per_group`: (ions, ions of multiple events) per group, if already counted."""
    import dataclasses

    from lime_apt.analysis.multiplicity import (
        _pme_from_true_event_counts,
        _response_matrix,
        _solve_true_event_counts,
        correct_multiplicity_for_efficiency,
        multiplicity_statistics,
    )

    mult = np.asarray(mult)
    event = np.asarray(event)
    if per_group is None:
        per_group = tuple(v.astype(np.float64) for v in _per_group(event, mult, n_groups))
    T_g, M_g = per_group
    decays = {int(m): np.asarray(d, dtype=np.float64) for m, d in sorted(decays.items())}
    d_all = sum(decays.values(), np.zeros(n_groups))
    d2 = decays.get(2, np.zeros(n_groups))
    total = float(T_g.sum()) - float(d_all.sum())
    pme = (float(M_g.sum()) - float(d_all.sum()) - float(d2.sum())) / total
    z = (M_g - d_all - d2 - pme * (T_g - d_all)) / total
    err = math.sqrt(n_groups / (n_groups - 1) * float(np.sum((z - z.mean()) ** 2))) if n_groups > 1 else 0.0
    groups = np.arange(n_groups)
    removed = {m: float(d.sum()) for m, d in decays.items()}
    removed_err = {m: _sum_and_error(groups, d, n_groups).error for m, d in decays.items()}
    if efficiency is None:
        return PmeWithoutDissociation(acceptance, pme, err, removed, removed_err=removed_err)

    stats = multiplicity_statistics(mult, event)
    counts = np.asarray(stats.event_counts, dtype=np.float64).copy()
    index = {int(m): k for k, m in enumerate(stats.multiplicities)}
    for m, n in removed.items():
        if n and m in index and m - 1 in index:
            counts[index[m]] -= n
            counts[index[m - 1]] += n
    corrected = correct_multiplicity_for_efficiency(dataclasses.replace(stats, event_counts=counts), efficiency, efficiency_err, n_max)
    # statistical part, per group: the linearised residual of the corrected PME, w = R^-T grad PME
    # per observed event of multiplicity k, and for a decay moved down from k to k - 1, w_{k-1} - w_k
    n_max = corrected.multiplicities.size
    observed = np.zeros(n_max)
    observed[np.asarray(stats.multiplicities) - 1] = counts
    true = _solve_true_event_counts(observed, efficiency, n_max)
    n_values = np.arange(1, n_max + 1)
    gradient = np.linalg.solve(
        _response_matrix(n_max, efficiency).T,
        n_values * ((n_values > 1) - _pme_from_true_event_counts(true)) / float(np.sum(n_values * true)),
    )
    first = np.flatnonzero(np.r_[True, event[1:] != event[:-1]])
    group_of_first = event[first].astype(np.int64) % n_groups
    zc = np.bincount(group_of_first, weights=gradient[mult[first] - 1], minlength=n_groups)
    for m, d in decays.items():
        if m <= n_max and m in index and m - 1 in index:
            zc = zc + (gradient[m - 2] - gradient[m - 1]) * d
    statistical = math.sqrt(n_groups / (n_groups - 1) * float(np.sum((zc - zc.mean()) ** 2))) if n_groups > 1 else 0.0
    return PmeWithoutDissociation(
        acceptance, pme, err, removed, efficiency, corrected.pme,
        float(math.hypot(corrected.pme_err_efficiency, statistical)), corrected.pme_err_efficiency, statistical,
        removed_err,
    )  # fmt: skip


# --- the relative peak width -------------------------------------------------------------------------


@dataclass(frozen=True)
class PeakWidthEstimate:
    """FWHM/m from single-isotope peaks of atomic ions (docs/user_guide.md#saxey-excess): `value` the median
    (None if no peak qualifies), `peaks` the peaks used as (label, m/n, FWHM/m, ions in window),
    `skipped` the single-isotope ranges left out as (label, reason)."""

    value: float | None
    peaks: tuple[tuple[str, float, float, int], ...]
    skipped: tuple[tuple[str, str], ...] = ()

    @property
    def spread(self) -> tuple[float, float] | None:
        if not self.peaks:
            return None
        values = [p[2] for p in self.peaks]
        return min(values), max(values)


PEAK_WIDTH_BIN = 0.002
PEAK_WIDTH_MIN_IONS = 1000


def _charge_text(n: int) -> str:
    return "+" if n == 1 else f" {n}+"


def estimate_relative_peak_width(
    m_n: np.ndarray, ranges: RrngData, min_ions: int = PEAK_WIDTH_MIN_IONS, block: int = 1 << 23
) -> PeakWidthEstimate:
    """Median FWHM/m of the single-isotope ranges of atomic ions (one isotope at one charge, found
    without the tolerance) that hold no isobar or other ion of the range file (a 2+ dimer alone
    does not exclude: it lies on every 1+ isotope of its element), from the smoothed histogram's
    half maximum (bins of `PEAK_WIDTH_BIN` Da, 5 bins smoothing; the study's `03_peak_widths`), of
    the peaks with at least `min_ions` ions in their window (1.5 times the range's half width, at
    least 0.15 Da). A peak whose smoothed histogram does not fall to half its maximum on both sides
    within that window is left out: its width would be the window's, not the peak's (e.g.
    125Te+ and 126Te+ of a chalcogenide, whose ranges are narrower than the peak). FWHM/m does not depend on m/n in
    the datasets of the study, but differs between species and charge states by up to a factor of
    3; hence a median, shown with its spread. What was left out, and why, is in `skipped`."""
    from lime_apt.analysis.charge_states import range_charge_states, range_overlaps
    from lime_apt.io.isotopes import natural_isotopes

    table = natural_isotopes()
    candidates = []
    skipped = []
    for state in range_charge_states(ranges):
        if state.charge is None or len(state.isotopes) != 1 or state.by_tolerance:
            continue
        label = f"{state.isotopes[0]}{state.element}{_charge_text(state.charge)}"
        kinds = {o.kind for o in range_overlaps(ranges, state)} - {"dimer"}
        if kinds:
            skipped.append((label, "another ion in its range" if "other_ion" in kinds else "an isobar in its range"))
            continue
        mass = next(i.mass for i in table[state.element] if i.mass_number == state.isotopes[0])
        centre = mass / state.charge
        half = 1.5 * max(0.5 * (state.upper - state.lower), 0.1)
        candidates.append((label, centre, half))
    if not candidates:
        return PeakWidthEstimate(None, (), tuple(skipped))
    lo = min(c - h for _, c, h in candidates) - 10 * PEAK_WIDTH_BIN
    hi = max(c + h for _, c, h in candidates) + 10 * PEAK_WIDTH_BIN
    n_bins = math.ceil((hi - lo) / PEAK_WIDTH_BIN)
    counts = np.zeros(n_bins, np.int64)
    for start in range(0, m_n.size, block):
        chunk = np.asarray(m_n[start : start + block], dtype=np.float64)
        k = np.floor((chunk - lo) / PEAK_WIDTH_BIN).astype(np.int64)
        counts += np.bincount(k[(k >= 0) & (k < n_bins)], minlength=n_bins)
    centres = lo + (np.arange(n_bins) + 0.5) * PEAK_WIDTH_BIN
    peaks = []
    for label, centre, half in candidates:
        a = math.floor((centre - half - lo) / PEAK_WIDTH_BIN)
        b = math.ceil((centre + half - lo) / PEAK_WIDTH_BIN)
        h, c = counts[a:b], centres[a:b]
        n = int(h.sum())
        if n < min_ions or h.size < 7:
            skipped.append((label, f"fewer than {min_ions} ions"))
            continue
        # smoothed only where all five bins lie in the window: zero padding at its edges would let a
        # peak wider than its window seem to fall to half its maximum there
        hs = np.convolve(h, np.ones(5) / 5, mode="valid")
        c = c[2:-2]
        k = int(np.argmax(hs))
        half_max = hs[k] / 2
        left = k
        while left > 0 and hs[left] > half_max:
            left -= 1
        right = k
        while right < hs.size - 1 and hs[right] > half_max:
            right += 1
        if hs[left] > half_max or hs[right] > half_max:
            skipped.append((label, "does not fall to half its maximum within its window"))
            continue
        x_left = np.interp(half_max, [hs[left], hs[left + 1]], [c[left], c[left + 1]])
        x_right = np.interp(half_max, [hs[right], hs[right - 1]], [c[right], c[right - 1]])
        peaks.append((label, float(c[k]), float((x_right - x_left) / c[k]), n))
    if not peaks:
        return PeakWidthEstimate(None, (), tuple(skipped))
    return PeakWidthEstimate(float(np.median([p[2] for p in peaks])), tuple(peaks), tuple(skipped))
