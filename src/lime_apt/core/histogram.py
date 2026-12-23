"""`np.histogramdd` over data that comes in blocks (issue #51).

`np.histogramdd` (and `np.histogram2d`, which calls it) stacks its sample into one float array and
makes several index arrays of 8 bytes per point; over every ion pair or every ion of a large
dataset that is gigabytes (3.9 GiB for the dead-time histogram of 65 million ions). Here the sample
is produced and counted block by block, so only block-sized arrays exist.

Bit-identical to one `np.histogramdd` call over the whole sample: a dimension given as a bin count
takes its edges from the extremes of the data -- those of all blocks -- through `np.histogramdd`
itself (called on just the per-dimension minima and maxima, which is all its edge computation
reads), and every block is then counted on those fixed edges, which is the code path the
whole-sample call takes after computing them. Counts of different blocks are whole numbers in
float64 and add up exactly.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from lime_apt.core.threads import ordered_map, thread_count

# Ions per block of `count_volumes` (issue #68). Counts are exact in any partition into blocks, so
# this is free to differ from `EVENT_BLOCK`; chosen by measurement (a script of the performance
# study, not published; 122 million ions, 8 threads, both histograms): 1, 2, 4 million ions per block
# took 9.2, 7.0, 6.0 s on 1 nm voxels and 4.9, 4.7, 4.7 s on 2 nm. Smaller blocks are slower on a
# fine grid, since every block makes and adds whole count volumes (10.9 million voxels at 1 nm).
VOLUME_BLOCK = 1 << 22
# Memory of one thread counting one block: `np.histogramdd` stacks the block into float64
# columns and makes int64 index arrays, about 60 bytes per ion of the block (measured 0.24 GiB
# per thread at 4 million ions), plus the block's own count volumes (8 bytes per voxel each;
# `volume_thread_count`). Measured on 122 million ions, 8 threads, 4 million ions per block:
# +2.8 GiB on 1 nm voxels (10.9 million), +1.5 GiB on 2 nm.
VOLUME_BYTES_PER_ION = 64
# Finding the extremes holds the block's selected columns only.
EXTREMES_BYTES_PER_ION = 16


def volume_thread_count(
    n_ions: int, n_voxels: int, n_selections: int, block_size: int | None = None, purpose: str = "volume histograms"
) -> int:
    """Threads for `count_volumes` (`lime_apt.core.threads.thread_count`, logged): per thread
    a block's temporaries and its `n_selections` count volumes of `n_voxels`."""
    block = VOLUME_BLOCK if block_size is None else block_size
    per_thread = VOLUME_BYTES_PER_ION * min(block, max(n_ions, 1)) + 8 * n_selections * n_voxels
    return thread_count(per_thread, n_blocks=-(-n_ions // block), purpose=purpose)


def extremes_thread_count(n_ions: int, block_size: int | None = None) -> int:
    """Threads for `extremes_in_blocks` (not logged: the counting that follows logs its own)."""
    block = VOLUME_BLOCK if block_size is None else block_size
    return thread_count(EXTREMES_BYTES_PER_ION * min(block, max(n_ions, 1)), n_blocks=-(-n_ions // block),
                        log_choice=False)  # fmt: skip


def histogramdd_in_blocks(
    blocks: Callable[[], Iterable[Sequence[np.ndarray]]], bins: Sequence
) -> tuple[np.ndarray, list[np.ndarray]]:
    """`np.histogramdd(sample, bins)` for a sample delivered in blocks.

    `blocks()` returns an iterable of blocks, each a sequence of D equally long 1-D arrays (one
    per dimension, the same dtype in every block); it is called once, or twice if some entry of
    `bins` is a bin count (first for the extremes). `bins` is one entry per dimension, a count or
    explicit edges, as for `np.histogramdd`. Returns `(counts, edges)` like it.
    """
    bins = list(bins)
    if any(np.ndim(b) == 0 for b in bins):
        lowest = highest = None
        empty = None
        for block in blocks():
            block = [np.asarray(column) for column in block]
            if empty is None:
                empty = [column[:0] for column in block]
            if not block[0].size:
                continue
            lo = [column.min() for column in block]
            hi = [column.max() for column in block]
            if lowest is None:
                lowest, highest = lo, hi
            else:
                lowest = [np.minimum(a, b) for a, b in zip(lowest, lo, strict=True)]
                highest = [np.maximum(a, b) for a, b in zip(highest, hi, strict=True)]
        if lowest is None:
            extremes = empty if empty is not None else [np.zeros(0)] * len(bins)
        else:
            extremes = [np.array([a, b]) for a, b in zip(lowest, highest, strict=True)]
        _, edges = np.histogramdd(tuple(extremes), bins=bins)
    else:
        edges = [np.asarray(b) for b in bins]

    counts = None
    for block in blocks():
        block_counts, _ = np.histogramdd(tuple(block), bins=edges)
        counts = block_counts if counts is None else counts + block_counts
    if counts is None:  # no block at all: counted on the edges, as an empty sample is
        counts, _ = np.histogramdd(tuple(np.zeros(0) for _ in bins), bins=edges)
    return counts, edges


def count_volumes(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    edges: Sequence[np.ndarray],
    selections: Callable[[int, int], Sequence[np.ndarray | None]],
    *,
    block_size: int | None = None,
    n_threads: int | None = None,
    cancel: threading.Event | None = None,
) -> list[np.ndarray]:
    """3D counts of ions on the explicit `edges`, one volume per selection (issue #68).

    `selections(start, stop)` gives, for the ions `start:stop`, one boolean mask per volume (None:
    every ion of the block); the number of masks must be the same for every block. Each volume is
    `np.histogramdd((x[m], y[m], z[m]), bins=edges)[0]` over the selected ions -- the same float64
    counts as one call over the whole dataset, since counts are whole numbers and add up exactly
    in any partition into blocks. Blocks of `block_size` ions (None: `VOLUME_BLOCK`) run on
    `n_threads` threads (None: `volume_thread_count`, from the free memory) and are added in
    block order. `cancel` is checked before each block starts
    (`lime_apt.core.threads.ordered_map`); once set, `lime_apt.core.pairs.Cancelled` is raised.
    `count_histograms` with the columns x, y, z.
    """
    n = int(np.asarray(x).shape[0])
    return count_histograms(
        lambda start, stop: (x[start:stop], y[start:stop], z[start:stop]), n, edges, selections,
        block_size=block_size, n_threads=n_threads, cancel=cancel,
    )  # fmt: skip


def count_histograms(
    columns: Callable[[int, int], Sequence[np.ndarray]],
    n: int,
    edges: Sequence[np.ndarray],
    selections: Callable[[int, int], Sequence[np.ndarray | None]],
    *,
    block_size: int | None = None,
    n_threads: int | None = None,
    cancel: threading.Event | None = None,
    purpose: str = "volume histograms",
) -> list[np.ndarray]:
    """`count_volumes` for any number of dimensions (issues #72, #76: the 2D maps of a
    projection): `columns(start, stop)` gives the coordinates of the `n` ions' block start:stop,
    one array per dimension of `edges` (computed per block, e.g. rotated ones, so no column of
    all ions needs to exist). Each histogram is `np.histogramdd` over the selected ions of every
    block, added in block order; the same rules, threads (`volume_thread_count`, logged under
    `purpose`) and cancel as `count_volumes`."""
    edges = [np.asarray(e) for e in edges]
    block_size = VOLUME_BLOCK if block_size is None else block_size
    if n_threads is None:
        n_cells = int(np.prod([e.size - 1 for e in edges]))
        n_threads = volume_thread_count(n, n_cells, len(selections(0, 0)), block_size, purpose)

    def count(block: tuple[int, int]) -> list[np.ndarray]:
        start, stop = block
        sample = tuple(columns(start, stop))
        out = []
        for mask in selections(start, stop):
            selected = sample if mask is None else tuple(c[mask] for c in sample)
            out.append(np.histogramdd(selected, bins=edges)[0])
        return out

    blocks = [(k, min(k + block_size, n)) for k in range(0, n, block_size)] or [(0, 0)]
    totals: list[np.ndarray] | None = None
    for counted in ordered_map(count, blocks, n_threads, cancel):
        totals = counted if totals is None else [t + c for t, c in zip(totals, counted, strict=True)]
    return totals


def extremes_in_blocks(
    columns: Sequence[np.ndarray],
    selection: Callable[[int, int], np.ndarray | None] | None = None,
    *,
    block_size: int | None = None,
    n_threads: int | None = None,
    cancel: threading.Event | None = None,
) -> tuple[list, list] | None:
    """The minimum and maximum of every column over the selected values, block by block on a
    thread pool -- the same NumPy scalars `column[selection].min()`/`.max()` give over all of them
    (a minimum is exact in any order). `selection(start, stop)` is a boolean mask of the block, or
    None for all of it. `block_size` None: `VOLUME_BLOCK`; `n_threads` None:
    `extremes_thread_count`. None when nothing is selected. `extremes_of_blocks` with these
    columns."""
    n = int(np.asarray(columns[0]).shape[0])
    return extremes_of_blocks(
        lambda start, stop: [c[start:stop] for c in columns], n, selection,
        block_size=block_size, n_threads=n_threads, cancel=cancel,
    )  # fmt: skip


def extremes_of_blocks(
    columns: Callable[[int, int], Sequence[np.ndarray]],
    n: int,
    selection: Callable[[int, int], np.ndarray | None] | None = None,
    *,
    block_size: int | None = None,
    n_threads: int | None = None,
    cancel: threading.Event | None = None,
) -> tuple[list, list] | None:
    """`extremes_in_blocks` of columns given per block (`columns(start, stop)`, as for
    `count_histograms`) over `n` ions."""
    block_size = VOLUME_BLOCK if block_size is None else block_size
    if n_threads is None:
        n_threads = extremes_thread_count(n, block_size)

    def block_extremes(block):
        start, stop = block
        mask = None if selection is None else selection(start, stop)
        if mask is not None and not mask.any():
            return None
        parts = columns(start, stop)
        if mask is not None:
            parts = [p[mask] for p in parts]
        return [p.min() for p in parts], [p.max() for p in parts]

    lowest = highest = None
    blocks = [(k, min(k + block_size, n)) for k in range(0, n, block_size)]
    for found in ordered_map(block_extremes, blocks, n_threads, cancel):
        if found is None:
            continue
        if lowest is None:
            lowest, highest = found
        else:
            lowest = [np.minimum(a, b) for a, b in zip(lowest, found[0], strict=True)]
            highest = [np.maximum(a, b) for a, b in zip(highest, found[1], strict=True)]
    return None if lowest is None else (lowest, highest)
