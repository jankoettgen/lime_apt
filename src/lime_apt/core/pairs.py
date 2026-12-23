"""Within-event ion-pair index generation.

Per CONTRIBUTING.md ("Code conventions"): never materialize a wide pair table with
data columns. Pairs are returned as two int32 index arrays into the
existing per-ion arrays (e.g. those from `lime_apt.io.epos.read_epos`);
derived quantities (mass difference, detector distance, time-of-flight
difference, ...) are computed on demand by indexing with `i` and `j`, not
stored per pair.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from typing import TypeVar

import numpy as np

R = TypeVar("R")


class Cancelled(Exception):
    """A computation was stopped between two blocks because its cancel flag was set.

    Raised by `EventMixingControl` and the analyses built on it when the
    `threading.Event` passed as `cancel` is set. It is not an error: no result exists, and the
    caller drops the computation.
    """


def _event_multiplicities(mult: np.ndarray, event: np.ndarray) -> np.ndarray:
    """Multiplicity of each distinct event, in event order."""
    _, first_of_event = np.unique(event, return_index=True)
    return mult[first_of_event]


def _select_mask(mult: np.ndarray, min_mult: int, max_mult: int | None) -> np.ndarray:
    selected = mult >= min_mult
    if max_mult is not None:
        selected &= mult <= max_mult
    return selected


def count_event_pairs(
    mult: np.ndarray, event: np.ndarray, min_mult: int = 2, max_mult: int | None = None
) -> int:
    """Count how many within-event ion pairs `event_pairs` would return, without generating them.

    Sum, over events whose multiplicity `k` is in `[min_mult, max_mult]`
    (`max_mult=None` means unbounded), of `k * (k - 1) // 2`. Call this
    before `event_pairs` to size memory for `i`/`j` on a large dataset.
    """
    event_mult = _event_multiplicities(mult, event)
    k = event_mult[_select_mask(event_mult, min_mult, max_mult)].astype(np.int64)
    return int(np.sum(k * (k - 1) // 2))


def event_pairs(
    mult: np.ndarray, event: np.ndarray, min_mult: int = 2, max_mult: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """All within-event ion-index pairs `(i, j)`, `i < j`, as two int32 arrays.

    `mult` and `event` are the per-ion arrays from CONTRIBUTING.md, "Code conventions" pattern. Only pairs from events whose
    multiplicity `k` is in `[min_mult, max_mult]` are included (`max_mult=
    None` means unbounded; pass equal `min_mult`/`max_mult` to select a
    single multiplicity). The default `min_mult=2` excludes multiplicity-1
    events, which contribute no pairs anyway.

    `i`/`j` index directly into the original per-ion arrays — no wide pair
    table with data columns is built. The only Python-level loop is over the
    pair "gap" `d = j - i`, bounded by the largest selected multiplicity
    minus one (a handful to a few dozen for real datasets); each iteration
    is one vectorized O(n_ions) pass, not a per-event or per-ion Python
    step. Total work is therefore O(n_ions * max_multiplicity) — linear in
    ion count, not quadratic in event size, and without the per-event
    Python overhead a loop over events would add. For each `d`, a pair
    `(i, i + d)` is within one event exactly when `event[i] == event[i + d]`
    — true precisely when `i .. i + d` stays inside one contiguous
    same-event block, since ion arrays are grouped by event in event order.

    The returned pairs are grouped by gap `d` (all `d=1` pairs, then all
    `d=2` pairs, ...), not sorted by event — do not rely on an event-wise
    order.
    """
    mult = np.asarray(mult)
    event = np.asarray(event)
    if mult.size != event.size:
        raise ValueError("mult and event must have the same length")

    selected = _select_mask(mult, min_mult, max_mult)
    max_d = int(mult[selected].max()) - 1 if np.any(selected) else 0

    # Per gap, the pair starts as int32 straight away (the int64 `flatnonzero` result is a
    # transient of one gap), then filled into the two result arrays and released part by part:
    # peak is a small multiple of the final 8 bytes per pair, not of int64 lists plus copies.
    parts = []
    for d in range(1, max_d + 1):
        same_event = (event[:-d] == event[d:]) & selected[:-d]
        parts.append(np.flatnonzero(same_event).astype(np.int32))
        del same_event

    total = sum(part.size for part in parts)
    i = np.empty(total, dtype=np.int32)
    j = np.empty(total, dtype=np.int32)
    pos = 0
    for d, part in enumerate(parts, start=1):
        i[pos : pos + part.size] = part
        j[pos : pos + part.size] = part
        j[pos : pos + part.size] += d
        pos += part.size
        parts[d - 1] = None
    return i, j


# How many times each multiple event is paired with a freshly drawn partner event to build an
# event-mixing control (`event_mixing_control_pairs`). Not a user setting: ten mixes make the
# control's own counting noise small next to that of the real pairs.
CONTROL_MIXES = 10


def event_starts(event: np.ndarray, dtype: type = np.int64) -> tuple[np.ndarray, np.ndarray]:
    """First ion index and ion count of every event, in event order.

    `event` is the per-ion event index from CONTRIBUTING.md, "Code conventions":
    contiguous 0..n_events-1, ions grouped by event in event order. `dtype` is the integer type
    of the result; `np.int32` halves it for datasets with fewer than 2**31 ions (the pair index
    arrays are int32 anyway).
    """
    n = event.size
    if n == 0:
        return np.empty(0, dtype), np.empty(0, dtype)
    starts = np.flatnonzero(np.r_[True, event[1:] != event[:-1]]).astype(dtype, copy=False)
    sizes = np.empty_like(starts)
    sizes[:-1] = starts[1:] - starts[:-1]
    sizes[-1] = n - starts[-1]
    return starts, sizes


def _draw_partner_events(
    sizes: np.ndarray, window: int, rng: np.random.Generator
) -> np.ndarray:
    """For every event, a randomly drawn partner event (or -1): another event of the same
    multiplicity whose position in the list of multiple events is at most `window` away.

    Only multiple events (size >= 2) take part; positions are counted in that list, not in
    the list of all events. The partner is drawn uniformly from the candidates that exist --
    near the start or end of the dataset there are simply fewer of them, nothing is clipped
    onto the first or last event. An event with no candidate, and every single event,
    gets -1.

    Returned as int32 (event ids), built in blocks of `CONTROL_BLOCK` events per multiplicity
    so the work arrays stay small next to the per-event result. The draws are the same numbers
    in the same order as one call over all events would make.
    """
    partner = np.full(sizes.size, -1, dtype=np.int32)
    multi = np.flatnonzero(sizes >= 2).astype(np.int32)  # event ids of multiple events, in time order
    multi_mult = sizes[multi]
    for m in np.unique(multi_mult):
        rank = np.flatnonzero(multi_mult == m).astype(np.int32)  # positions in the multiple-event list, sorted
        for first in range(0, rank.size, CONTROL_BLOCK):
            at = rank[first : first + CONTROL_BLOCK]
            lo = np.searchsorted(rank, at - window, side="left")
            hi = np.searchsorted(rank, at + window, side="right")  # exclusive
            n_candidates = hi - lo - 1  # every event is its own candidate; leave it out
            has = n_candidates > 0
            own = np.arange(first, first + at.size)
            pick = lo[has] + rng.integers(0, n_candidates[has])
            pick += pick >= own[has]  # step over the event itself
            partner[multi[at[has]]] = multi[rank[pick]]
    return partner


# Pairs handled at once when the real or control pairs are walked in blocks. Bounds the size of
# every per-pair temporary (a handful of 8-byte arrays, i.e. a few 100 MB), whatever the ion count.
CONTROL_BLOCK = 1 << 22

# Memory per thread when blocks of pairs are counted on threads (`count_real`, `count_mixes`,
# `pair_thread_count`), per pair of a block: the events, draws and ion indices of the blocks in
# flight and the counting's own temporaries (masses or distances). Measured on a dataset of 122
# million ions (155 million pairs used, Saxey significance and g(r), 8 threads, blocks of 4 million pairs): about 32
# bytes; twice that leaves room for blocks finishing out of order.
PAIR_BYTES_PER_THREAD = 64


def pair_thread_count(
    n_pairs: int, block_size: int, result_bytes: int = 0, fixed_bytes: int = 0, purpose: str = "pairs"
) -> int:
    """Threads for counting `n_pairs` pairs in blocks of `block_size` (`lime_apt.core.threads.
    thread_count`, logged): per thread `PAIR_BYTES_PER_THREAD` per pair of a block plus two
    results of `result_bytes` (one being made, one waiting to be added), and `fixed_bytes`
    for the whole computation; at most one per block (the blocks of one pass, e.g. one mix)."""
    # local: core.threads imports this module
    from lime_apt.core.threads import thread_count

    per_thread = PAIR_BYTES_PER_THREAD * min(block_size, max(n_pairs, 1)) + 2 * result_bytes
    return thread_count(per_thread, fixed_bytes, n_blocks=-(-n_pairs // block_size), purpose=purpose)


def _clone_generator(rng: np.random.Generator) -> np.random.Generator:
    """An independent generator in exactly the state of `rng`."""
    clone = np.random.Generator(type(rng.bit_generator)())
    clone.bit_generator.state = rng.bit_generator.state
    return clone


class EventMixingControl:
    """Event-mixing control for the real pairs `(i, j)`, walked in blocks of at most
    `block_size` pairs so memory does not grow with the number of pairs or of mixes.

    The rules are those of `event_mixing_control_pairs`, which explains them. This class
    is that function's engine: given the same `rng` state it draws exactly the same numbers in
    the same order and yields the same control pairs -- only not all at once. Per mix the
    stream is: partner events, then the position of the "own" ion of every pair that has a
    partner, then the position of the partner's ion. Blocks cannot simply be drawn one after
    the other (own, partner, own, partner, ...) without changing that order, so a mix runs
    over the blocks twice: once on a copy of `rng` that only advances past the "own"
    positions, then again with `rng` itself drawing them while the copy draws the partner
    positions, which start where that first pass ended. That second pass leaves `rng` at the
    end of the mix, as the all-at-once code did.

    What is fixed by the window and the multiplicities alone -- event starts and sizes, which
    real pairs have a partner (`n_real`), how many events do not (`n_without_partner`) -- is
    computed once, not per mix. Construction draws the partner events of the first mix, so
    `rng` must not be used elsewhere between construction and the iteration below.

    Use: `real_blocks()` for the real pairs with a partner; `control_mixes(mixes)` for the
    control pairs of each mix as an iterator of blocks (or `control_blocks(mixes)`, all mixes
    as one flat stream of blocks). Run the iteration to its end before using `rng` again.
    `count_real(count, n_threads)` and `count_mixes(count, mixes, n_threads)` are the same walks
    with each block handed to `count` on a thread pool, the results in block order (see there).

    `cancel` (keyword only) is a `threading.Event`: whenever it is set, the next block that would
    be walked -- in the constructor, `real_blocks` or a mix, and between two mixes -- raises
    `Cancelled` instead. Nothing else changes: without it, or while it is not set, the numbers
    drawn and yielded are exactly the same.
    """

    def __init__(
        self,
        event: np.ndarray,
        i: np.ndarray,
        j: np.ndarray,
        window: int,
        rng: np.random.Generator,
        block_size: int = CONTROL_BLOCK,
        *,
        cancel: threading.Event | None = None,
    ) -> None:
        self._cancel = cancel
        self._event = np.asarray(event)
        self._i = np.asarray(i)
        self._j = np.asarray(j)
        self._window = window
        self._rng = rng
        self._block = max(int(block_size), 1)
        self._starts, self._sizes = event_starts(self._event, np.int32)
        self._partner = _draw_partner_events(self._sizes, window, rng)

        has_pair = np.zeros(self._sizes.size, dtype=bool)
        n_real = 0
        for sl in self._slices():
            pair_event = self._event[self._i[sl]]
            has_pair[pair_event] = True
            n_real += int(np.count_nonzero(self._partner[pair_event] >= 0))
        self.n_real = n_real
        self.n_without_partner = int(np.count_nonzero(has_pair & (self._partner < 0)))

    @property
    def block_size(self) -> int:
        """Pairs per block of the walks."""
        return self._block

    def _check_cancel(self) -> None:
        if self._cancel is not None and self._cancel.is_set():
            raise Cancelled

    def _slices(self) -> Iterator[slice]:
        for start in range(0, self._i.size, self._block):
            self._check_cancel()
            yield slice(start, start + self._block)

    def used_mask(self) -> np.ndarray:
        """Per real pair: does its event have a partner (True), i.e. is it kept."""
        return self._partner[self._event[self._i]] >= 0

    def events_with_partner(self) -> np.ndarray:
        """Per event of the dataset: does it have a partner (it has one in every mix or in none:
        that depends on the window and the multiplicities only)."""
        return self._partner >= 0

    def real_blocks(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """The real pairs that have a partner, block by block, in the order of `(i, j)`."""
        for sl in self._slices():
            keep = self._partner[self._event[self._i[sl]]] >= 0
            yield self._i[sl][keep], self._j[sl][keep]

    def _events_with_partner(self, sl: slice) -> tuple[np.ndarray, np.ndarray]:
        pair_event = self._event[self._i[sl]]
        pair_partner = self._partner[pair_event]
        keep = pair_partner >= 0
        return pair_event[keep], pair_partner[keep]

    def _mix_blocks(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        rng_own = self._rng
        rng_partner = _clone_generator(rng_own)
        for sl in self._slices():  # advance past the "own" positions, discarding them
            own, _ = self._events_with_partner(sl)
            rng_partner.integers(0, self._sizes[own])
        for sl in self._slices():
            own, other = self._events_with_partner(sl)
            a = self._starts[own] + rng_own.integers(0, self._sizes[own])
            b = self._starts[other] + rng_partner.integers(0, self._sizes[other])
            yield a, b
        rng_own.bit_generator.state = rng_partner.bit_generator.state

    def control_mixes(self, mixes: int) -> Iterator[Iterator[tuple[np.ndarray, np.ndarray]]]:
        """One block iterator per mix, for `max(mixes, 1)` mixes; each mix has `n_real` pairs.

        The first mix uses the partners drawn at construction, every further one draws its own
        (`_draw_partner_events`) from `rng`. Each mix's iterator must be run to its end before
        the next one is taken from this generator -- they share `rng`.
        """
        for mix in range(max(mixes, 1)):
            self._check_cancel()
            if mix:
                self._partner = None  # release the last mix's table before the next is built
                self._partner = _draw_partner_events(self._sizes, self._window, self._rng)
            yield self._mix_blocks()

    def control_blocks(self, mixes: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Control pairs `(a, b)` of all `max(mixes, 1)` mixes, block by block, mix after mix."""
        for mix_blocks in self.control_mixes(mixes):
            yield from mix_blocks

    # --- counting on threads (issue #68) ---------------------------------------------------------
    #
    # `count_real` and `count_mixes` hand every block to `count` on a thread pool
    # (`lime_apt.core.threads.ordered_map`) and yield what it returns in block order, so a sum built
    # from the results in that order is the one-thread sum, bit for bit. Every random number is
    # still drawn on the calling thread, in the order of `control_mixes`; only what draws nothing
    # runs on the threads: finding the events of a block's pairs (before the draw), the ion indices
    # and `count` (after it). The first pass of a mix keeps the own positions it draws on the copy
    # of `rng` (one byte per pair of the mix, `uint8`, while no event has more than 256 ions), and
    # the second pass uses them instead of drawing the same numbers again with `rng` (the copy and
    # `rng` start a mix in the same state). That saves one draw in three; it is the only per-pair
    # array of a whole mix, does not grow with the number of mixes, and is left out (the numbers
    # are drawn twice, as in `control_mixes`) when an event is larger than 256 ions.

    def count_real(self, count: Callable[[np.ndarray, np.ndarray], R], n_threads: int = 1) -> Iterator[R]:
        """`count(i_used, j_used)` for every block of `real_blocks`, in block order, on `n_threads`
        threads. `cancel` is checked before every block."""
        # local: core.threads imports this module
        from lime_apt.core.threads import ordered_map

        def one(sl: slice) -> R:
            keep = self._partner[self._event[self._i[sl]]] >= 0
            return count(self._i[sl][keep], self._j[sl][keep])

        return ordered_map(one, self._slices(), n_threads, self._cancel)

    def count_mixes(
        self, count: Callable[[np.ndarray, np.ndarray], R], mixes: int, n_threads: int = 1
    ) -> Iterator[Iterator[R]]:
        """Per mix (`max(mixes, 1)`), an iterator of `count(a, b)` for every block of control pairs,
        in block order, on `n_threads` threads: the very pairs `control_mixes` yields, from the
        same numbers drawn in the same order on the calling thread (see above). Each mix's
        iterator must be run to its end before the next one is taken; `rng` is then left where
        `control_mixes` leaves it."""
        # local: core.threads imports this module
        from lime_apt.core.threads import ordered_map

        def one(drawn: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> R:
            own_start, own_pos, other_start, other_pos = drawn
            # the dtypes of `_mix_blocks`: int32 starts plus the int64 draw
            return count(own_start + own_pos.astype(np.int64, copy=False), other_start + other_pos)

        for mix in range(max(mixes, 1)):
            self._check_cancel()
            if mix:
                self._partner = None  # release the last mix's table before the next is built
                self._partner = _draw_partner_events(self._sizes, self._window, self._rng)
            yield ordered_map(one, self._drawn_blocks(n_threads), n_threads, self._cancel)

    def _drawn_blocks(
        self, n_threads: int
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """`_mix_blocks` as its parts: per block the starts of the own and partner events and the
        positions drawn in them, `(own_start, own_pos, other_start, other_pos)`. The events are
        found on threads; the draws are made here, in the order of `_mix_blocks`."""
        # local: core.threads imports this module
        from lime_apt.core.threads import ordered_map

        keep_own = self._sizes.size == 0 or int(self._sizes.max()) <= 256  # positions fit uint8
        sizes, starts = self._sizes, self._starts

        def own_sizes(sl: slice) -> np.ndarray:
            return sizes[self._events_with_partner(sl)[0]]

        def events(sl: slice) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
            own, other = self._events_with_partner(sl)
            return starts[own], None if keep_own else sizes[own], starts[other], sizes[other]

        rng_own = self._rng
        rng_partner = _clone_generator(rng_own)
        kept: list[np.ndarray | None] = []
        for own_size in ordered_map(own_sizes, self._slices(), n_threads, self._cancel):
            drawn = rng_partner.integers(0, own_size)  # advance past the "own" positions
            if keep_own:
                kept.append(drawn.astype(np.uint8))
            del drawn
        for k, (own_start, own_size, other_start, other_size) in enumerate(
            ordered_map(events, self._slices(), n_threads, self._cancel)
        ):
            if keep_own:
                own_pos, kept[k] = kept[k], None
            else:
                own_pos = rng_own.integers(0, own_size)
            yield own_start, own_pos, other_start, rng_partner.integers(0, other_size)
        rng_own.bit_generator.state = rng_partner.bit_generator.state


def event_mixing_control_pairs(
    event: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    window: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """One event-mixing control set for the real pairs `(i, j)`:
    `(a, b, used, n_without_partner)`.

    Every multiple event draws one partner event (see `_draw_partner_events`): another event
    of the same multiplicity at most `window` multiple events away. For each real pair of an
    event, the control pair is a randomly chosen ion of the event and a randomly chosen ion of
    its partner, drawn independently. So a control pair always joins two different events of
    the same multiplicity, never a single event.

    Why random positions: ions within an event are stored in arrival (time-of-flight) order,
    i.e. roughly sorted by mass. A real pair of independent ions is an unordered pair of two
    independent draws; keeping fixed positions -- ion k of one event with ion l of the other,
    as an earlier version did -- copies that sorting into the control and distorts it by
    construction. On a synthetic dataset with no correlation at all but mass-sorted events,
    that version produced Saxey significances of up to +-99 sigma at the self-mass nodes;
    random positions on both sides stay at noise level (docs/user_guide.md#pair-correlation-method, docs/user_guide.md#saxey-normalized).

    An event without a partner contributes no control pair. `used` marks the real pairs that
    do have one, so a caller can leave the others out of the real distribution as well;
    `n_without_partner` counts the events without a partner among those the real pairs come
    from. Whether an event has a partner depends only on the window and the multiplicities,
    not on the random draw, so `used` is the same for every mix.

    This materializes one whole mix (`a`, `b` and `used` have one entry per real pair or per used
    pair); analyses that only count control pairs use `EventMixingControl` and never hold more
    than a block of them.
    """
    control = EventMixingControl(event, i, j, window, rng)
    blocks = list(control.control_blocks(1))
    if blocks:
        a = np.concatenate([block[0] for block in blocks])
        b = np.concatenate([block[1] for block in blocks])
    else:
        a = b = np.empty(0, dtype=np.int64)
    return a, b, control.used_mask(), control.n_without_partner
