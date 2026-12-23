"""Depth of the reconstruction, and the depth of sections of the measurement (issue #47).

Which way z points is not recorded in an `.epos` file: it is a convention of the reconstruction
software. The first evaporated ions are the top of the specimen (depth 0), so the direction is
read off each dataset: `depth_direction` takes the sign of the correlation of z with the ion
sequence. z falls with the measurement (negative correlation, depth = top - z) in the
reconstructed files examined so far (the top at z = 0), and
rises (depth = z - top) in a reconstruction made the other way round. With a correlation weaker than
`MIN_CORRELATION` in magnitude (a z that hardly follows the sequence, as in random test data) the
direction is not clear and `CONVENTION_SIGN`, z falling, is taken; `DepthDirection.assumed` says so.

Depth 0 is the top of the reconstruction: the largest z where z falls, the smallest where it rises
(`DepthDirection.top`), so depth is never negative; a stray ion beyond the specimen would move it.
Every depth axis of the program (the field view's course and map sections, the PME profiles along z)
goes through this module.
"""

from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass

import numpy as np

from lime_apt.core.events import EVENT_BLOCK, event_blocks
from lime_apt.core.pairs import Cancelled

# z falls with the measurement: depth = top - z. What is taken where the data do not say.
CONVENTION_SIGN = -1.0
# The direction is read off the data when the correlation of z with the ion sequence is at least
# this strong in magnitude.
MIN_CORRELATION = 0.5
# At most this many evenly spaced ions go into that correlation (a strided read of a memory map).
MAX_CORRELATION_SAMPLES = 20_000


@dataclass(frozen=True)
class DepthDirection:
    """Which way depth runs in z: `sign` -1 where z falls with the measurement (depth = top - z),
    +1 where it rises (depth = z - top). `correlation` is the Pearson correlation of z with the ion
    sequence that decided it (NaN if there was none); `assumed` is True where it was too weak
    (`MIN_CORRELATION`) and `CONVENTION_SIGN` was taken instead."""

    sign: float
    correlation: float
    assumed: bool

    def top(self, z_low: float, z_high: float) -> float:
        """The z of the top of the reconstruction, from the smallest and largest z."""
        return z_high if self.sign < 0 else z_low

    def depth(self, z, top: float):
        """Depth below `top` (nm, positive downward) of the z values `z`."""
        return self.sign * (np.asarray(z, dtype=np.float64) - top) + 0.0  # + 0.0: no -0.0 at the top

    def describe(self) -> str:
        """A line for the user: how the direction was found."""
        way = "z falls with the measurement" if self.sign < 0 else "z rises with the measurement"
        if self.assumed:
            r = "no correlation" if not np.isfinite(self.correlation) else f"r = {self.correlation:.2f}"
            return f"Depth direction assumed ({r} between z and the ion sequence is too weak): {way}."
        return f"Depth direction from the data: {way} (r = {self.correlation:.2f} between z and the ion sequence)."


ASSUMED = DepthDirection(CONVENTION_SIGN, float("nan"), True)


def depth_direction(z: np.ndarray, max_samples: int = MAX_CORRELATION_SAMPLES) -> DepthDirection:
    """The depth direction of a dataset from its per-ion z (a memory map will do): the sign of the
    correlation of z with the ion index, over at most `max_samples` evenly spaced ions. The top is
    where the first ions are. A correlation weaker than `MIN_CORRELATION` in magnitude gives the
    convention (`CONVENTION_SIGN`) with `assumed` set."""
    z = np.asarray(z)
    if z.size < 3:
        return ASSUMED
    step = max(z.size // max_samples, 1)
    sample = np.asarray(z[::step], dtype=np.float64)
    index = np.arange(sample.size, dtype=np.float64)
    finite = np.isfinite(sample)
    sample, index = sample[finite], index[finite]
    if sample.size < 3 or np.ptp(sample) == 0:
        return ASSUMED
    r = float(np.corrcoef(index, sample)[0, 1])
    if not np.isfinite(r) or abs(r) < MIN_CORRELATION:
        return DepthDirection(CONVENTION_SIGN, r, True)
    return DepthDirection(-1.0 if r < 0 else 1.0, r, False)


def profile_over_depth(
    edges: np.ndarray, *values: np.ndarray, direction: DepthDirection = ASSUMED
) -> tuple[np.ndarray, ...]:
    """A profile along z, turned to run over the depth: `edges` (one longer than each of `values`)
    become depth edges rising from 0 at the top of the reconstruction, and `values` are put in the
    same order. Returns `(depth_edges, *values)`, as new arrays.

    Where z falls with the measurement a profile along z lists the deepest bin first, so everything
    is reversed; where z rises the bins already run from the top down and only the edges are shifted
    to start at 0. Drawn as they are, a profile along falling z would have the first ions at the
    right of the plot."""
    edges = np.asarray(edges, dtype=np.float64)
    if direction.sign < 0:
        depth_edges = (edges[-1] - edges)[::-1]
        return (depth_edges, *(np.asarray(v)[::-1] for v in values))
    return (edges - edges[0], *(np.asarray(v) for v in values))


# The depth range shown for a section runs between these quantiles of its ions' depths, so a few
# stray ions do not stretch it (`SectionDepths.q_low`, `q_high`).
RANGE_QUANTILES = (0.001, 0.999)
# Bins of the histogram per section those quantiles are read from: their resolution is the
# section's full depth range over this number.
QUANTILE_BINS = 65536


@dataclass
class SectionDepths:
    """Depth (nm) of sections of the measurement: the mean, smallest and largest depth of the ions
    in each, and, if asked for (`section_depths(..., quantiles=True)`), the depth range between the
    0.1 % and 99.9 % quantiles of their depths (`q_low`, `q_high`; `RANGE_QUANTILES`), which a few
    stray ions do not stretch. Every ion counts for the mean and stays in its section. NaN for a section without an ion with a finite z. `direction`
    is the depth direction the depths were made with."""

    mean: np.ndarray
    low: np.ndarray
    high: np.ndarray
    direction: DepthDirection = ASSUMED
    q_low: np.ndarray | None = None
    q_high: np.ndarray | None = None


def section_depths(
    z: np.ndarray,
    event: np.ndarray,
    sections: int,
    cancel: threading.Event | None = None,
    direction: DepthDirection | None = None,
    quantiles: bool = False,
) -> SectionDepths:
    """Depth of the `sections` parts of the measurement of equal numbers of events -- the same
    cut as `lime_apt.analysis.field.FieldMap`'s sequence bins, so section k here is section k of a
    field map made with `sections` sequence bins. `z` and `event` are per-ion arrays (a memory map
    will do), `event` in order; blockwise, cancelable through `cancel`. `direction` defaults to
    `depth_direction(z)`.

    Every ion of the section counts, whatever its range: the depth belongs to the section, not to a
    pair or an event selection. With `quantiles`, `q_low` and `q_high` come from a second pass, a
    histogram of `QUANTILE_BINS` bins per section between its smallest and largest z (4 bytes a
    bin: 13 MB for 50 sections), so their resolution is the section's full range over that number;
    without, they are None."""
    if sections < 1:
        raise ValueError("sections must be >= 1")
    event = np.asarray(event)
    if event.size == 0:
        raise ValueError("no ions")
    if direction is None:
        direction = depth_direction(z)
    first = int(event[0])
    n_events = int(event[-1]) - first + 1
    total = np.zeros(sections)
    count = np.zeros(sections, dtype=np.int64)
    low = np.full(sections, np.inf)
    high = np.full(sections, -np.inf)
    for start, stop in event_blocks(event, EVENT_BLOCK):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        block = np.asarray(z[start:stop], dtype=np.float64)
        section = (np.asarray(event[start:stop], dtype=np.int64) - first) * sections // n_events
        keep = np.isfinite(block)
        block, section = block[keep], section[keep]
        if not block.size:
            continue
        # `event` is in order, so `section` never decreases: one run per section in the block
        starts = np.concatenate(([0], np.flatnonzero(np.diff(section)) + 1))
        ids = section[starts]
        total[ids] += np.add.reduceat(block, starts)
        count[ids] += np.diff(np.append(starts, block.size))
        low[ids] = np.minimum(low[ids], np.minimum.reduceat(block, starts))
        high[ids] = np.maximum(high[ids], np.maximum.reduceat(block, starts))
    empty = count == 0
    if empty.all():
        nan = np.full(sections, np.nan)
        quantile_nan = (nan.copy(), nan.copy()) if quantiles else (None, None)
        return SectionDepths(nan, nan.copy(), nan.copy(), direction, *quantile_nan)
    top = direction.top(float(low[~empty].min()), float(high[~empty].max()))
    mean_z = np.where(empty, np.nan, total / np.maximum(count, 1))
    depth_a = direction.depth(np.where(empty, np.nan, low), top)
    depth_b = direction.depth(np.where(empty, np.nan, high), top)
    q_low = q_high = None
    if quantiles:
        q_z_low, q_z_high = _section_quantiles(z, event, sections, first, n_events, low, high, count, cancel)
        q_a, q_b = direction.depth(q_z_low, top), direction.depth(q_z_high, top)
        q_low, q_high = np.minimum(q_a, q_b), np.maximum(q_a, q_b)
    return SectionDepths(
        direction.depth(mean_z, top), np.minimum(depth_a, depth_b), np.maximum(depth_a, depth_b), direction,
        q_low, q_high,
    )  # fmt: skip


def _section_quantiles(z, event, sections, first, n_events, low, high, count, cancel):
    """The z of the `RANGE_QUANTILES` of the ions of each section (NaN for an empty one), from a
    histogram per section between its smallest and largest z (`low`, `high`), blockwise."""
    histograms = np.zeros((sections, QUANTILE_BINS), dtype=np.int32)
    spans = np.where(count > 0, high - low, 0.0)
    for start, stop in event_blocks(event, EVENT_BLOCK):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        block = np.asarray(z[start:stop], dtype=np.float64)
        section = (np.asarray(event[start:stop], dtype=np.int64) - first) * sections // n_events
        keep = np.isfinite(block)
        block, section = block[keep], section[keep]
        if not block.size:
            continue
        # `event` is in order, so `section` never decreases: one run per section in the block
        starts = np.concatenate(([0], np.flatnonzero(np.diff(section)) + 1, [block.size]))
        for a, b in itertools.pairwise(starts):
            s = section[a]
            if spans[s] == 0:
                continue
            index = ((block[a:b] - low[s]) / spans[s] * QUANTILE_BINS).astype(np.int64)
            histograms[s] += np.bincount(np.minimum(index, QUANTILE_BINS - 1), minlength=QUANTILE_BINS).astype(np.int32)
    out = []
    for q in RANGE_QUANTILES:
        values = np.full(sections, np.nan)
        for s in np.flatnonzero(count > 0):
            if spans[s] == 0:
                values[s] = low[s]
                continue
            cumulative = np.cumsum(histograms[s], dtype=np.int64)
            target = q * cumulative[-1]
            b = int(np.searchsorted(cumulative, target, side="left"))
            before = cumulative[b - 1] if b > 0 else 0
            inside = histograms[s, b]
            fraction = (target - before) / inside if inside else 0.0
            values[s] = low[s] + (b + fraction) / QUANTILE_BINS * spans[s]
        out.append(values)
    return out[0], out[1]
