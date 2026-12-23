"""Walking the per-ion arrays event by event, in blocks, without sorting them (issue #51); and the
per-ion multiplicity from what a file stores (issue #147, at the end).

`event` is the per-ion event index of CONTRIBUTING.md, "Code conventions": ions grouped by
event, events in order, so `event` never decreases. Several analyses used `np.unique(event)` to
find each event's first ion and its size, or to group ions by event; on a dataset of 65 million
ions that sorts copies of int64 arrays over all ions (about 0.5 GiB each). With `event` in order,
the same answers follow from where `event` changes, and per-event work can go in blocks of whole
events, so its transients stay block-sized.

Each function here gives exactly the result of the `np.unique`-based code it replaces -- the
same values in the same order, the same dtypes -- and falls back to that code for an `event`
array that is not in order (`events_in_order`), which the convention never produces but a caller
may pass.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

# Ions per block. Large enough that the per-block overhead is negligible, small enough that a
# block's transients (a few arrays of 8 bytes per ion) stay around 100 MB.
EVENT_BLOCK = 1 << 22


def events_in_order(event: np.ndarray, block_size: int | None = None) -> bool:
    """Whether `event` never decreases (ions grouped by event, events in order), checked in
    blocks so no array over all ions is made."""
    block_size = block_size or EVENT_BLOCK
    event = np.asarray(event)
    for start in range(1, event.size, block_size):
        stop = min(start + block_size, event.size)
        if np.any(event[start:stop] < event[start - 1 : stop - 1]):
            return False
    return True


def event_blocks(event: np.ndarray, block_size: int | None = None) -> Iterator[tuple[int, int]]:
    """`(start, stop)` ion ranges of about `block_size` ions that cover `event` in order, each
    cut at an event boundary, so no event is split between two blocks. `event` must be in order
    (`events_in_order`); one event larger than `block_size` makes a block of its own size."""
    block_size = block_size or EVENT_BLOCK
    event = np.asarray(event)
    n = event.size
    start = 0
    while start < n:
        stop = min(start + block_size, n)
        if stop < n:
            # move the cut to the first ion of the next event at or after `stop`
            last = event[stop - 1]
            stop = start + int(np.searchsorted(event[start:], last, side="right"))
        yield start, stop
        start = stop


def first_ions_and_counts(event: np.ndarray, block_size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Index of the first ion of every event and its number of ions, in event order.

    Exactly `np.unique(event, return_index=True, return_counts=True)[1:]` (int64 both), found
    from where `event` changes, block by block, when `event` is in order; for any other `event`
    by that very call.
    """
    block_size = block_size or EVENT_BLOCK
    event = np.asarray(event)
    if not events_in_order(event, block_size):
        _, first, counts = np.unique(event, return_index=True, return_counts=True)
        return first, counts
    first = first_ions(event, block_size)
    counts = np.empty_like(first)
    if first.size:
        counts[:-1] = first[1:] - first[:-1]
        counts[-1] = event.size - first[-1]
    return first, counts


def first_ions(event: np.ndarray, block_size: int | None = None) -> np.ndarray:
    """Index of the first ion of every event, in event order: exactly
    `np.unique(event, return_index=True)[1]` (int64), as `first_ions_and_counts` finds it. The
    result is filled in place in a second pass over `event`, so nothing but it and block-sized
    arrays is made."""
    block_size = block_size or EVENT_BLOCK
    event = np.asarray(event)
    if not events_in_order(event, block_size):
        return np.unique(event, return_index=True)[1]
    n = event.size
    if n == 0:
        return np.empty(0, np.intp)

    def changes(start, stop):
        return event[start:stop] != event[start - 1 : stop - 1]

    total = 1 + sum(int(np.count_nonzero(changes(s, min(s + block_size, n)))) for s in range(1, n, block_size))
    first = np.empty(total, np.intp)
    first[0] = 0
    filled = 1
    for start in range(1, n, block_size):
        found = np.flatnonzero(changes(start, min(start + block_size, n)))
        first[filled : filled + found.size] = found
        first[filled : filled + found.size] += start
        filled += found.size
    return first


# --- the per-ion multiplicity from what a file stores (issue #147) ------------------------------
#
# LIME's convention: every ion carries the multiplicity of its event (pulse), the number of ions
# detected on that pulse -- the same value, >= 1, on every ion of the event. The files store it
# otherwise; the two converters below give LIME's convention from what they store.

# A pulse number (pulse + pulse delta) further than this from a whole number is refused.
PULSE_NUMBER_TOLERANCE = 1e-6


class IonsPerPulseError(ValueError):
    """Ions-per-pulse counts (first-ion convention) that do not describe whole pulses.

    `kind` says what is wrong: "no_first_ion" (every count is 0), "announced" (the counts add up to
    `announced` ions, not to the number of ions), "structure" (they add up, but a count disagrees
    with the zeros after it; `position` is the index of the first ion where a pulse was announced to
    start and a 0 stands)."""

    def __init__(self, message: str, kind: str, *, announced: int | None = None, position: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.announced = announced
        self.position = position


def _mult_dtype(largest: int) -> type | None:
    """The smallest unsigned type of the multiplicity, or None when not even uint16 holds
    `largest` (the caller then keeps the type of the counts)."""
    for dtype in (np.uint8, np.uint16):
        if largest <= np.iinfo(dtype).max:
            return dtype
    return None


def _misplaced_first_ion(first: np.ndarray, sizes: np.ndarray, block_size: int | None) -> tuple[int, int] | None:
    """`(k, ion)` of the first pulse `k` whose start, as the sizes before it give it, is not a first
    ion (`first` False), or None. `sizes` must add up to `first.size`: then every start lies in the
    array, and when every start is a first ion, the starts are exactly the first ions (as many of
    each) and every pulse has as many zeros after it as its count says. In blocks of pulses."""
    block_size = block_size or EVENT_BLOCK
    offset = 0
    for begin in range(0, sizes.size, block_size):
        block = sizes[begin : begin + block_size].astype(np.int64)
        ends = np.cumsum(block)
        ends += offset
        starts = ends - block
        misplaced = ~first[starts]
        if misplaced.any():
            k = int(np.argmax(misplaced))
            return begin + k, int(starts[k])
        offset = int(ends[-1])
    return None


def first_ion_counts(counts: np.ndarray, block_size: int | None = None) -> np.ndarray:
    """The nonzero ions-per-pulse counts (one per pulse, in order, the type of `counts`), after
    checking that `counts` describes whole pulses.

    `counts` is per ion in the first-ion convention of .epos files (and of CAMECA's software): the
    first ion of a pulse carries the number of ions of the pulse, every further ion of it 0. Raises
    `IonsPerPulseError` (a `ValueError`) when every count is 0, when the counts do not add up to the
    number of ions, and when a count disagrees with the number of zeros after it -- among them
    leading or orphaned zeros, as a subset (e.g. an ROI) leaves when it cuts away the first ion of a
    pulse. `ValueError` for an array that is not 1-D integers, or holds a negative count. An empty
    `counts` gives an empty result. Besides the result, a boolean per ion and block-sized arrays."""
    counts = np.asarray(counts)
    if counts.ndim != 1:
        raise ValueError(f"the ions-per-pulse counts must be a 1-D array, got shape {counts.shape}")
    if counts.size == 0:
        return counts[:0]
    if counts.dtype.kind not in "iu":
        raise ValueError(f"the ions-per-pulse counts must be integers, got {counts.dtype}")
    if counts.dtype.kind == "i" and counts.min() < 0:
        raise ValueError(f"an ions-per-pulse count is negative (ion {int(np.argmax(counts < 0))})")
    first = counts > 0
    sizes = counts[first]
    if sizes.size == 0:
        raise IonsPerPulseError("Every ions-per-pulse count is 0: no ion is marked as the first ion of a pulse.", "no_first_ion")
    announced = int(sizes.sum(dtype=np.uint64))
    if announced != counts.size:
        message = f"The ions-per-pulse counts announce {announced} ions, but there are {counts.size}."
        if not first[0]:
            message += (
                " The first ion carries 0, so it is not the first ion of a pulse: a subset (e.g. an ROI) "
                "cut away the first ion of a pulse, or the array does not start at a pulse."
            )
        raise IonsPerPulseError(message, "announced", announced=announced)
    misplaced = _misplaced_first_ion(first, sizes, block_size)
    if misplaced is not None:
        k, ion = misplaced
        if k == 0:
            message = (
                "The first ion carries 0, so it is not the first ion of a pulse (leading zeros): a subset "
                "(e.g. an ROI) cut away the first ion of a pulse, or the array does not start at a pulse."
            )
        else:
            size = int(sizes[k - 1])
            message = (
                f"The count {size} at ion {ion - size} announces a pulse of {size} ions, but ion {ion}, "
                "where the next pulse would start, carries 0: a count disagrees with the number of zeros after it."
            )
        raise IonsPerPulseError(message, "structure", position=ion)
    return sizes


def _multiplicity_of_pulses(sizes: np.ndarray) -> np.ndarray:
    """Per ion, the size of its pulse, from the sizes of the pulses in order: uint8, uint16 for a
    pulse of more than 255 ions, the type of `sizes` beyond 65535."""
    dtype = _mult_dtype(int(sizes.max()) if sizes.size else 0)
    return np.repeat(sizes if dtype is None else sizes.astype(dtype), sizes)


def multiplicity_from_ions_per_pulse(counts: np.ndarray) -> np.ndarray:
    """Per-ion multiplicity in LIME's convention from ions-per-pulse counts in the first-ion
    convention of .epos files and CAMECA's software.

    `counts` (N,): the first ion of a pulse carries the number of ions of the pulse, every further
    ion of it 0. Ions per pulse 1, 1, 2, 3, 1 are stored as 1, 1, 2, 0, 3, 0, 0, 1 and give 1, 1,
    2, 2, 3, 3, 3, 1: every ion the size of its pulse. The result is uint8 (uint16 for a pulse of
    more than 255 ions, the type of `counts` beyond 65535), as `lime_apt.io.epos.read_epos` gives
    `mult`, which uses the same check (`first_ion_counts`).

    Apply it to the whole dataset, before a subset is taken. On a subset (e.g. an ROI) that cut
    away the first ion of a pulse, the zeros of that pulse are orphaned and this raises
    `ValueError` (`IonsPerPulseError`), as for any count that disagrees with the zeros after it or
    counts that do not add up to the number of ions.
    """
    return _multiplicity_of_pulses(first_ion_counts(counts))


def multiplicity_from_pulses(
    pulse: np.ndarray, pulse_delta: np.ndarray, tolerance: float = PULSE_NUMBER_TOLERANCE
) -> np.ndarray:
    """Per-ion multiplicity in LIME's convention from the pulse number of every ion.

    `pulse` (N,) is the pulse number as CAMECA's software stores it, float32, which cannot hold
    every whole number beyond 2**24; `pulse_delta` (N,) its correction to the exact number (the
    section "pulseDelta", a short; not "Pulse Delta", the pulses since the last event). The pulse
    number of an ion is `float64(pulse) + float64(pulse_delta)`; it must be a whole number to within
    `tolerance`, else `ValueError` (also for a NaN or an infinite value), and is then taken as
    int64. The multiplicity of an ion is the number of ions with the same pulse number, wherever
    they stand in the arrays: no order is assumed. The result is uint8 (uint16 for a pulse of more
    than 255 ions, else int64).

    Apply it to the whole dataset, before a subset is taken: on a subset (e.g. an ROI) the ions of
    a pulse outside it are missing, and the multiplicity of the others comes out too small -- without
    an error, since nothing in the pulse numbers shows it (`multiplicity_from_ions_per_pulse` notices
    the orphaned zeros instead).

    Memory: a few float64 and int64 arrays over all ions at once (sorting for `np.unique`), about
    40 bytes per ion besides the result.
    """
    pulse = np.asarray(pulse)
    pulse_delta = np.asarray(pulse_delta)
    if pulse.ndim != 1 or pulse_delta.ndim != 1:
        raise ValueError(f"pulse and pulse_delta must be 1-D arrays, got shapes {pulse.shape} and {pulse_delta.shape}")
    if pulse.shape != pulse_delta.shape:
        raise ValueError(f"pulse and pulse_delta must have one entry per ion each, got {pulse.size} and {pulse_delta.size}")
    if pulse.size == 0:
        return np.empty(0, np.uint8)
    if pulse.dtype.kind not in "fiu" or pulse_delta.dtype.kind not in "fiu":
        raise ValueError(f"pulse and pulse_delta must be numbers, got {pulse.dtype} and {pulse_delta.dtype}")
    number = pulse.astype(np.float64)
    number += pulse_delta.astype(np.float64)
    finite = np.isfinite(number)
    if not finite.all():
        ion = int(np.argmin(finite))
        raise ValueError(f"the pulse number of ion {ion} is not finite ({number[ion]})")
    del finite
    whole = np.rint(number)
    off = np.abs(number - whole) > tolerance
    if off.any():
        ion = int(np.argmax(off))
        raise ValueError(
            f"the pulse number of ion {ion}, pulse + pulse_delta = {number[ion]!r}, is not a whole number"
        )
    del number, off
    pulse_number = whole.astype(np.int64)
    del whole
    _, inverse, sizes = np.unique(pulse_number, return_inverse=True, return_counts=True)
    dtype = _mult_dtype(int(sizes.max()))
    return sizes.astype(np.int64 if dtype is None else dtype)[inverse.reshape(-1)]
