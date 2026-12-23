"""Ratios of per-ion counts, with their statistical errors taken over events.

Every fraction this package reports -- PME, a local PME per bin or voxel, PMI, an atom or
species fraction -- is a ratio of two sums over ions, `sum Z_i / sum N_i`. The ions of one
multiple event are not independent (that correlation is the point of a multiple-event
measurement), so a binomial error over ions is too small. The independent unit is the event:
grouping the ions of each event (within one bin) into `Z_eb = sum of Z_i` and
`N_eb = sum of N_i`, the ratio is a ratio estimator over events, and its linearized
(delta-method) variance is

    Var(p_b) = n_b / (n_b - 1) * sum_e (Z_eb - p_b N_eb)^2 / (sum_e N_eb)^2,

with `n_b` the number of events contributing to bin `b` (docs/user_guide.md#statistics-procedures and docs/user_guide.md#multiplicity-errors). An event whose ions fall into several bins contributes to each of them with only
the ions in that bin. For a count, `sum_e Z_eb`, the corresponding error is
`sqrt(sum_e Z_eb^2)`.

Pure numpy, vectorized: the (bin, event) groups from a stable sort by bin of ions whose events
are in order (issue #68; else from one `np.unique` over (bin, event) keys, as before), then
`np.bincount`s. Both give the same groups in the same order, and the same sums: within a group
the ions keep their order, so every sum adds the same numbers in the same order.

Memory (issue #51): with `event` in order (CONTRIBUTING.md, "Code conventions") the ions go in
blocks of whole events (`lime_apt.core.events.event_blocks`), in two passes -- the per-bin sums,
then the squared residuals against the ratio -- so beyond the inputs only block-sized arrays and
the per-bin results exist. Done at once, the float64 and int64 copies, the keys and the sort of
`np.unique` over all ions took 5 GiB on a dataset of 65 million ions. The result is bit-identical
either way: the groups of one block are those of the whole array for the events in it, in the same
(bin, event) order, and every per-bin sum is accumulated group by group in that order
(`np.add.at`, as `np.bincount` does over all groups at once). An `event` not in order goes as one
block, which is the computation done at once.

Threads (issue #91): `ratios_in_blocks` makes the groups of the blocks on a thread pool and adds
them up in block order (`_RatioSums`, the very operations of the loop), for several ratios of the
same blocks at once; the groups of the first pass are kept for the second as far as memory allows.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from lime_apt.core.events import EVENT_BLOCK, event_blocks, events_in_order
from lime_apt.core.pairs import Cancelled
from lime_apt.core.threads import (
    free_memory_bytes,
    memory_reserve_bytes,
    ordered_map,
    thread_count,
)


@dataclass
class BinnedRatio:
    """`ratio[b] = numerator[b] / denominator[b]` per bin, with errors over events.

    `numerator`/`denominator` are the per-bin sums; `ratio` is NaN where `denominator` is 0.
    `ratio_err` is the delta-method error above, NaN for fewer than two contributing events
    (`n_events`). `numerator_err` is the error of the count `numerator`, `sqrt(sum_e Z_eb^2)`.
    """

    ratio: np.ndarray
    ratio_err: np.ndarray
    numerator: np.ndarray
    numerator_err: np.ndarray
    denominator: np.ndarray
    n_events: np.ndarray


def histogram_bin_index(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Per-value bin index as `np.histogram(values, edges)` assigns it: half-open bins, the last
    one closed on the right; -1 for a value outside `[edges[0], edges[-1]]` or NaN."""
    values = np.asarray(values)
    edges = np.asarray(edges)
    n_bins = edges.size - 1
    index = np.searchsorted(edges, values, side="right") - 1
    index[values == edges[-1]] = n_bins - 1
    index[(index < 0) | (index >= n_bins) | ~np.isfinite(values)] = -1
    return index


def _groups(
    event: np.ndarray,
    numerator: np.ndarray,
    denominator: np.ndarray | None,
    bin_index: np.ndarray | None,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(z_group, n_group, bin_group)`: the sums of `Z` and `N` of every (bin, event) group of
    these ions, ordered by bin, then event, and each group's bin. Ions outside `0..n_bins-1`
    or with both weights 0 belong to no group."""
    z = np.asarray(numerator, dtype=np.float64)
    n = np.ones(event.size) if denominator is None else np.asarray(denominator, dtype=np.float64)
    b = np.zeros(event.size, dtype=np.int64) if bin_index is None else np.asarray(bin_index, np.int64)

    keep = (b >= 0) & (b < n_bins) & ((z != 0) | (n != 0))
    event, z, n, b = event[keep].astype(np.int64), z[keep], n[keep], b[keep]
    if not event.size:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
    if np.all(event[1:] >= event[:-1]):
        return _groups_of_ordered_events(event, z, n, b, n_bins)
    span = int(event.max()) - int(event.min()) + 1
    key = b * span + (event - int(event.min()))
    del b
    groups, inverse = np.unique(key, return_inverse=True)
    del key
    z_group = np.bincount(inverse, weights=z)
    n_group = np.bincount(inverse, weights=n)
    return z_group, n_group, groups // span


def _groups_of_ordered_events(event, z, n, b, n_bins):
    """`_groups` for kept ions whose events are in order (issue #68): a stable sort by bin keeps
    the event order within each bin, so groups are runs of equal (bin, event), in the order of
    `np.unique`'s keys, and each group's ions stay in their order -- the same sums, 1.6 times as
    fast as `np.unique` on 4 million ions (a radix sort for 16-bit bins)."""
    small = np.int16 if n_bins <= np.iinfo(np.int16).max else np.int64
    order = np.argsort(b.astype(small), kind="stable")
    b, event, z, n = b[order], event[order], z[order], n[order]
    new = np.empty(b.size, dtype=bool)
    new[0] = True
    np.not_equal(b[1:], b[:-1], out=new[1:])
    new[1:] |= event[1:] != event[:-1]
    group = np.cumsum(new) - 1
    z_group = np.bincount(group, weights=z)
    n_group = np.bincount(group, weights=n)
    return z_group, n_group, b[new]


def ratio_over_events(
    event: np.ndarray,
    numerator: np.ndarray,
    denominator: np.ndarray | None = None,
    bin_index: np.ndarray | None = None,
    n_bins: int = 1,
) -> BinnedRatio:
    """Per-bin ratio `sum Z / sum N` over ions, with its error over events (module docstring).

    `event`, `numerator` (`Z_i`) and, if given, `denominator` (`N_i`, default 1 per ion) and
    `bin_index` (default: every ion in bin 0) are per-ion arrays of equal length. An ion with a
    `bin_index` outside `0..n_bins-1`, or with both weights 0, is ignored; it does not count
    as a contribution of its event either.
    """
    event = np.asarray(event)
    numerator = np.asarray(numerator)
    if denominator is not None:
        denominator = np.asarray(denominator)
    if bin_index is not None:
        bin_index = np.asarray(bin_index)
    sizes = {event.size, numerator.size}
    sizes |= {a.size for a in (denominator, bin_index) if a is not None}
    if len(sizes) != 1:
        raise ValueError("event, numerator, denominator and bin_index must have the same length")

    if events_in_order(event):
        blocks = list(event_blocks(event, EVENT_BLOCK))
    else:
        blocks = [(0, event.size)]

    def block_groups(start, stop, first):
        groups = _groups(
            np.asarray(event[start:stop]),
            numerator[start:stop],
            None if denominator is None else denominator[start:stop],
            None if bin_index is None else bin_index[start:stop],
            n_bins,
        )
        return [groups], None

    # the blocks on threads (issue #91), bit for bit `ratio_over_event_blocks` over them
    (ratio,), _ = ratios_in_blocks(
        blocks, block_groups, [n_bins], bytes_per_ion=RATIO_BYTES_PER_ION, purpose="ratio over events"
    )
    return ratio


# Memory of one thread per ion of a block of `ratio_over_events`: `_groups`' float64 weights,
# int64 bins and events, their kept copies, the sort (measured about 37 bytes per ion on a dataset of 122 million ions).
RATIO_BYTES_PER_ION = 64


def ratio_over_event_blocks(ion_blocks: Callable[[], Iterable[tuple]], n_bins: int = 1) -> BinnedRatio:
    """`ratio_over_events` for ions delivered in blocks, for a caller that makes a per-ion input
    (e.g. a bin index) block by block instead of over all ions at once.

    `ion_blocks()` returns an iterable of `(event, numerator, denominator, bin_index)` blocks
    (`denominator`/`bin_index` may be None, as for `ratio_over_events`). It is called twice and
    must give the same blocks both times. Each block holds whole events, and every event of a
    later block comes after those of earlier blocks (blocks of `event_blocks` do); then the result
    is bit-identical to `ratio_over_events` over the concatenated blocks.
    """

    def groups():
        """Per block: the (bin, event) groups of the block's ions, as `_groups` gives them."""
        for event, numerator, denominator, bin_index in ion_blocks():
            yield _groups(np.asarray(event), numerator, denominator, bin_index, n_bins)

    return ratio_from_group_blocks(groups, n_bins)


def ratio_from_group_blocks(group_blocks: Callable[[], Iterable[tuple]], n_bins: int = 1) -> BinnedRatio:
    """`ratio_over_event_blocks` from the blocks' (bin, event) groups (`_groups` of each block):
    `group_blocks()` is called twice and must give the same groups in the same block order both
    times -- groups kept from one pass over the ions, or computed again (issue #68: the
    proxigrams keep them, and compute them twice only when memory is short)."""
    sums = _RatioSums(n_bins)
    for groups in group_blocks():
        sums.add(groups)
    sums.start_residuals()
    for groups in group_blocks():
        sums.add_residuals(groups)
    return sums.result()


class _RatioSums:
    """The per-bin sums of `ratio_from_group_blocks`, fed one block's groups at a time: the first
    pass (`add`, every block in block order), then the second (`start_residuals`, then
    `add_residuals` for every block in block order) and `result`. The same operations on the same
    numbers in the same order as one loop over the blocks, so any caller that feeds the blocks in
    order -- one after the other, or as a thread pool hands them back (`ordered_map`) -- gets the
    same bits (issue #91)."""

    def __init__(self, n_bins: int) -> None:
        self.n_bins = n_bins
        self.z_sum = np.zeros(n_bins)
        self.n_sum = np.zeros(n_bins)
        self.z_sq_sum = np.zeros(n_bins)
        self.n_events = np.zeros(n_bins, dtype=np.intp)
        self.n_groups = 0

    def add(self, groups: tuple) -> None:
        z_group, n_group, bin_group = groups
        np.add.at(self.z_sum, bin_group, z_group)
        np.add.at(self.n_sum, bin_group, n_group)
        np.add.at(self.z_sq_sum, bin_group, z_group**2)
        self.n_events += np.bincount(bin_group, minlength=self.n_bins)
        self.n_groups += bin_group.size

    def start_residuals(self) -> None:
        if self.n_groups == 0:
            # `np.bincount` of no groups is int64 even with weights: what this returned all along
            empty = np.bincount(np.zeros(0, np.intp), weights=np.zeros(0), minlength=self.n_bins)
            self.z_sum = self.n_sum = self.z_sq_sum = empty
        with np.errstate(divide="ignore", invalid="ignore"):
            self.ratio = np.where(self.n_sum > 0, self.z_sum / self.n_sum, np.nan)
        self.sum_sq = np.zeros(self.n_bins) if self.n_groups else self.z_sq_sum

    def add_residuals(self, groups: tuple) -> None:
        z_group, n_group, bin_group = groups
        with np.errstate(divide="ignore", invalid="ignore"):
            residual = z_group - self.ratio[bin_group] * n_group
            np.add.at(self.sum_sq, bin_group, residual**2)

    def result(self) -> BinnedRatio:
        n_events, n_sum = self.n_events, self.n_sum
        with np.errstate(divide="ignore", invalid="ignore"):
            variance = n_events / (n_events - 1.0) * self.sum_sq / n_sum**2
        ratio_err = np.where((n_events >= 2) & (n_sum > 0), np.sqrt(variance), np.nan)
        return BinnedRatio(
            ratio=self.ratio,
            ratio_err=ratio_err,
            numerator=self.z_sum,
            numerator_err=np.sqrt(self.z_sq_sum),
            denominator=n_sum,
            n_events=n_events,
        )


def _groups_nbytes(groups: list[tuple]) -> int:
    return sum(int(a.nbytes) for g in groups for a in g)


def ratios_in_blocks(
    blocks: Sequence[tuple[int, int]],
    block_groups: Callable[[int, int, bool], tuple[list[tuple], object]],
    n_bins: Sequence[int],
    *,
    bytes_per_ion: int,
    n_threads: int | None = None,
    keep_groups: bool | None = None,
    cancel=None,
    purpose: str = "ratio over events",
) -> tuple[list[BinnedRatio], list]:
    """Several `ratio_over_event_blocks` over the same blocks of ions, on a thread pool (issue
    #91): `([BinnedRatio of every ratio], [extra of every block])`.

    `blocks` are `(start, stop)` ranges of whole events in event order (`event_blocks`).
    `block_groups(start, stop, first)` gives, for the ions start:stop, the (bin, event) groups
    (`_groups`) of each ratio -- a list with one entry per ratio, `n_bins[k]` bins for the k-th --
    and, when `first` is True, anything else the caller wants of the block (`extra`, collected in
    block order and returned; ignored when `first` is False). Work that the ratios share, e.g.
    reading and assigning the ions, is done once per block that way.

    The blocks run on `n_threads` threads (None: `thread_count` with `bytes_per_ion` times the
    largest block per thread), and their groups are combined in block order (`_RatioSums`), so
    every ratio is bit-identical to `ratio_over_event_blocks` over the same blocks. The second
    pass (the residuals of the error) takes the groups kept from the first instead of going over
    the ions again, as far as memory allows: `keep_groups` True keeps all, False none, None (the
    default) keeps the groups of the first blocks as long as they fit in the free memory less the
    reserve and the threads' share; the blocks after them are computed again in the second pass,
    with the same result. `cancel` is checked before every block (`lime_apt.core.pairs.Cancelled`).
    """
    n_bins = list(n_bins)
    if n_threads is None:
        block = max((stop - start for start, stop in blocks), default=1)
        n_threads = thread_count(bytes_per_ion * block, n_blocks=len(blocks), purpose=purpose)
    if keep_groups is None:
        free = free_memory_bytes()
        block = max((stop - start for start, stop in blocks), default=1)
        budget = None if free is None else free - memory_reserve_bytes() - n_threads * bytes_per_ion * block
    else:
        budget = None if keep_groups else -1
    sums = [_RatioSums(n) for n in n_bins]
    kept: list = []
    kept_bytes = 0
    keeping = budget is None or budget >= 0
    extras = []
    for groups, extra in ordered_map(lambda b: block_groups(b[0], b[1], True), blocks, n_threads, cancel):
        for s, g in zip(sums, groups, strict=True):
            s.add(g)
        extras.append(extra)
        if keeping:
            kept_bytes += _groups_nbytes(groups)
            keeping = budget is None or kept_bytes <= budget
            if keeping:
                kept.append(groups)
    for s in sums:
        s.start_residuals()
    n_kept = len(kept)
    for i in range(n_kept):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        groups, kept[i] = kept[i], None  # dropped once used
        for s, g in zip(sums, groups, strict=True):
            s.add_residuals(g)
    again = ordered_map(lambda b: block_groups(b[0], b[1], False)[0], blocks[n_kept:], n_threads, cancel)
    for groups in again:
        for s, g in zip(sums, groups, strict=True):
            s.add_residuals(g)
    return [s.result() for s in sums], extras
