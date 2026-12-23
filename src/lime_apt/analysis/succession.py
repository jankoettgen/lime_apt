"""Successor matrix: which species follows which, how fast and how close on the detector (issue #50).

The co-evaporation analysis looks at species that evaporate together, in one event. This one
looks at the time order: for each ordered pair of classes A -> B (A in event e, B in event e+1),
how often B follows A, how soon (the pulse gap between the two events) and how close the two ions
land on the detector -- each against a control, so that a cell says whether that pair differs from
what the same events would show in a random order or with a random partner. Basis: docs/user_guide.md#succession-method.

Pairs, classes and quantities:

- Slot `k` is the pair of consecutive events (k, k+1). Its gap is `pslep(k+1)`, the raw pulse
  count since the previous event (first ion only, CONTRIBUTING.md, "Code conventions"), divided by
  the local mean of all gaps over `±window` events -- so a drifting evaporation rate does not show
  as an effect; 1 is the local average. "Next pulse" means `pslep(k+1) == 1`.
- Default version: both events are single events; the class of each is its species. Species
  with at least `min_singles` single events get a class of their own (most frequent first), rarer
  ranged species form "other", ions outside every range (`species_index == -1`) "unranged", ions in
  the ranges of several species (`species_index == -2`) "ambiguous"; "other", "unranged" and
  "ambiguous" exist only when they have members.
- `all_events=True`: every pair of consecutive events, every ion of e with every ion of e+1,
  each ion pair weighted `1 / (m_e * m_e+1)`, so every pair of events weighs 1 in total --
  otherwise the few events of high multiplicity, with `m_e * m_e+1` ion pairs each, would decide
  the cells of the species they contain. Pairs that involve an event with
  `m >= big_multiplicity` (default 8) enter no cell and are only counted
  (`n_pairs_excluded_big`, counted the same way in the single-event version, where those pairs are
  no single-event pairs anyway): above about m = 8 the multiplicity distribution of a LEAP 5000 XS run
  can show a step that points to a per-pulse acquisition limit.
- Per cell: the (weighted) number of pairs; the mean normalized gap; P(next pulse); P(detector
  distance < 2 mm) and P(< 5 mm).

Controls and errors:

- *Order control* (count, gap, P(next)): the events permuted at random within consecutive blocks
  of `block` events, `n_controls` times (at least 2: the spread over the permutations enters the
  error and cannot be estimated from one, which would leave the error too small -- the error
  from one permutation was clearly smaller than from two or more;
  `ValueError` below 2). The gaps stay in their slots; the events move with their species and
  positions. Its mean is the control value, its spread over the permutations enters the error.
- *Partner control* (distances): the second ion of each pair replaced by an ion of the same class
  from a random event within `±partner_window` events of the first (not the first event, not its
  real successor): how close A and a B from nearby in time land anyway. Compared per pair.
- Errors: block bootstrap over the measurement (blocks of `bootstrap_block` slots, by default
  1000, enlarged so there are at most 4096 blocks), `n_bootstrap` replicates; for the
  order-control quantities the spread of the control is added in quadrature. z = excess / error.
- `direction`: (A -> B) - (B -> A) of gap, P(next), P(< 2 mm), P(< 5 mm), with its bootstrap
  error (for gap and P(next) plus the spread of the control's own direction difference). The
  counts carry no direction: every class is entered as often as it is left (bookkeeping), so
  N(A -> B) - N(B -> A) can only reflect a circulation over three or more classes.
- `baseline`: the same quantities pooled over all cells, against the same controls. Consecutive
  events land close together on the detector regardless of species (evaporation in local bursts),
  and pairs of single events have longer gaps than random slots where multiple events are
  followed quickly. Every cell carries this; a cell is to be read against the baseline and its
  neighbors (row, column, reverse order), not against zero.

A fixed `seed` gives bit-identical results for the same inputs on the same machine (all random
draws come from generators seeded from it; the bootstrap sums use one matrix product).

Memory: per event a few arrays (first-ion index, size, gap, class, position; about 30 bytes per
event), the per-block sums of the bootstrap (`10 * n_classes**2` numbers per block), and the pairs
of one chunk of about a million slots at a time; no pair table for the whole dataset is built.
With `all_events=True` add the ion indices per class for the partner control (4 bytes per ion).
Measured (defaults): 2.9 M events 4 s, 0.3 GiB; 28.7 M events,
65 M ions, 41 s, 1.2 GiB on top of the loaded data. `all_events=True` is several times slower --
every ion pair of every slot, in the data and in each order-control run: 8 s for 2.9 M events, about
6 minutes and 1.6 GiB for 28.7 M events -- so a view should start it only on request and keep it
cancelable.

What the result does not say (docs/user_guide.md#succession-method): no direction from counts; closeness only
against the baseline; the gap is the time to the next registered event, not an energy; "same
place" is the detector, not the lattice site. Observed multiplicity -- and with it which events are
single events -- depends on the detection efficiency, so matrices from instruments with different
efficiency are not directly comparable.
"""

from __future__ import annotations

import dataclasses
import threading
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from lime_apt.analysis.detector import FORWARD_FILLED_PSLEP, _later_ions_nonzero
from lime_apt.core.pairs import Cancelled, event_starts
from lime_apt.core.threads import ordered_map, thread_count

QUANTITIES = ("count", "gap", "next", "d_lt2", "d_lt5")
DIRECTION_QUANTITIES = ("gap", "next", "d_lt2", "d_lt5")
_CHUNK_SLOTS = 1 << 20
_MAX_BOOTSTRAP_BLOCKS = 4096
_PARTNER_TRIES = 6
# columns of the per-block sums: weight, weight * gap, weight * next, weight * (d < 2),
# weight * (d < 5), and over the pairs with a partner: v, v * (d < 2), v * (d < 5),
# v * (partner d < 2), v * (partner d < 5)
_N_COLS = 10
# Memory of one thread pairing one chunk of an order-control permutation (`_Context.control_run`):
# the chunk's index, class, weight and gap arrays, about 200 bytes per slot of the chunk (measured
# on a dataset of 122 million ions: no increase per thread worth counting at a chunk of about a million slots).
_PERMUTATION_BYTES_PER_SLOT = 200
# Memory of one thread going through one chunk of the data with the partner control (`_data_pass`):
# the chunk's pairs, the partners' distances and the ten weighted columns.
_DATA_BYTES_PER_SLOT = 400
# Events per block of the preparation (`_prepare`, `_normalized_gaps`, `prepare_partner`), and the
# memory of one thread with one block: the ions' later-ion mask and pslep, the events' gathered
# fields, class masks and sort indices.
_PREPARE_BLOCK = 1 << 20
_PREPARE_BYTES_PER_EVENT = 64


@dataclass
class CellQuantity:
    """One quantity per ordered pair of classes, rows = predecessor A, columns = successor B.

    `value`: the data; `control`: the control's value (order control for count, gap and P(next);
    partner control for the distances); `excess`: `value - control` (for the distances the
    paired difference over the pairs that have a partner); `err`: its error; `z = excess / err`.
    All `(n_classes, n_classes)` arrays; NaN where a cell has no pairs.
    """

    value: np.ndarray
    control: np.ndarray
    excess: np.ndarray
    err: np.ndarray
    z: np.ndarray


@dataclass
class DirectionDifference:
    """`diff[a, b]` = quantity(A -> B) - quantity(B -> A); antisymmetric, zero on the diagonal."""

    diff: np.ndarray
    err: np.ndarray
    z: np.ndarray


@dataclass
class Baseline:
    """A quantity pooled over every cell, against the same control: what consecutive events of the
    version show regardless of their classes."""

    value: float
    control: float
    excess: float
    err: float
    z: float


@dataclass
class SuccessorMatrix:
    """Result of `successor_matrix`. `class_names[k]` names row and column `k`; `class_species[k]`
    lists the species indices in class `k` (empty for "unranged" and "ambiguous")."""

    class_names: list[str]
    class_species: list[list[int]]
    all_events: bool
    count: CellQuantity
    gap: CellQuantity
    next: CellQuantity
    d_lt2: CellQuantity
    d_lt5: CellQuantity
    direction: dict[str, DirectionDifference]
    baseline: dict[str, Baseline]
    n_events: int
    n_single_events: int
    n_single_events_per_class: np.ndarray
    n_pairs_excluded_big: int
    n_pairs_without_partner: float
    parameters: dict = field(default_factory=dict)
    parts: SuccessionParts | None = None  # to extend to more permutations (`successor_matrix`)


@dataclass(frozen=True)
class SuccessionParts:
    """Everything a `SuccessorMatrix` is assembled from (issue #68): the classes, the data's block
    sums and bootstrap replicates, the counts -- which the number of order-control permutations
    does not change -- and the control runs computed so far, `runs[r]` for permutation `r`
    (`(3, n_classes**2)`: count, weight * gap, weight * next per cell).

    Permutation `r` is drawn from generators seeded from `(seed, r)` and the chunk alone, so it is
    the same whatever the number of permutations asked for: a matrix with fewer permutations takes
    the first runs (`successor_matrix_from_parts`), one with more computes only the missing ones
    (`successor_matrix(..., parts=)`), bit for bit as a computation from scratch. `settings`
    holds every parameter but `n_controls`; parts are only used for the same settings."""

    settings: tuple
    class_names: list
    class_species: list
    total: np.ndarray
    reps: np.ndarray
    n_events: int
    n_single_events: int
    n_single_events_per_class: np.ndarray
    n_pairs_excluded_big: int
    bootstrap_block: int
    runs: tuple = ()


def successor_matrix(
    species_index: np.ndarray,
    species_names: Sequence[str],
    event: np.ndarray,
    raw_pslep: np.ndarray,
    det_x: np.ndarray,
    det_y: np.ndarray,
    *,
    min_singles: int = 5000,
    all_events: bool = False,
    big_multiplicity: int = 8,
    window: int = 500,
    block: int = 1000,
    n_controls: int = 5,
    partner_window: int = 500,
    n_bootstrap: int = 200,
    bootstrap_block: int | None = None,
    seed: int = 0,
    cancel: threading.Event | None = None,
    parts: SuccessionParts | None = None,
    n_threads: int | None = None,
) -> SuccessorMatrix:
    """Successor matrix of a dataset (see the module docstring for definitions and controls).

    Per-ion inputs: `species_index` (as from `lime_apt.io.rrng.assign_species`; -1 =
    unranged, -2 = ambiguous), `event` (event index, CONTRIBUTING.md, "Code conventions"),
    `raw_pslep` (the raw field, nonzero only on an event's first ion -- a forward-filled one is
    refused with `ValueError`), `det_x`, `det_y` (mm). `species_names` names the species indices.

    `cancel` is a `threading.Event`; when it is set, the next chunk of slots raises
    `lime_apt.core.pairs.Cancelled`.

    `parts`, the `SuccessorMatrix.parts` of an earlier call with the same inputs and settings
    (all but `n_controls`), skips the data pass and computes only the permutations it does not
    hold yet (issue #68); the result is bit-identical to a computation without it. The data pass
    and the permutations run their chunks on `n_threads` threads (None: from the free memory,
    `lime_apt.core.threads.thread_count`, for each of the two), counted in chunk order.
    """
    _check_parameters(n_controls, block, window, partner_window, n_bootstrap)
    settings = _settings(min_singles, all_events, big_multiplicity, window, block, partner_window, n_bootstrap,
                         bootstrap_block, seed)  # fmt: skip
    if parts is not None and parts.settings != settings:
        raise ValueError("parts of a successor matrix with other settings")
    if parts is not None and len(parts.runs) >= n_controls:
        return successor_matrix_from_parts(parts, n_controls)
    ctx, info = _prepare(
        species_index, species_names, event, raw_pslep, det_x, det_y, min_singles=min_singles, all_events=all_events,
        big_multiplicity=big_multiplicity, window=window, partner_window=partner_window, cancel=cancel,
        n_threads=n_threads,
    )  # fmt: skip
    n = ctx.n
    # whole permutation blocks per chunk; smaller chunks for all events (several ion pairs per slot)
    chunk_slots = _CHUNK_SLOTS // 4 if all_events else _CHUNK_SLOTS
    chunk = -(-chunk_slots // block) * block

    if parts is None:
        n_slots = max(n - 1, 0)
        bblock = bootstrap_block or max(1000, -(-n_slots // _MAX_BOOTSTRAP_BLOCKS))
        data_threads = n_threads
        if data_threads is None:
            data_threads = thread_count(_DATA_BYTES_PER_SLOT * min(chunk, max(n, 1)), n_blocks=-(-n // chunk),
                                        purpose="successor matrix data pass")  # fmt: skip
        total, reps = _data_pass(ctx, bblock, chunk, seed, n_bootstrap, data_threads)
        parts = SuccessionParts(
            settings, info["class_names"], info["class_species"], total, reps, int(n), info["n_single_events"],
            info["n_single_events_per_class"], info["n_pairs_excluded_big"], bblock,
        )  # fmt: skip

    # order control: only the permutations not computed yet
    new_runs = []
    if len(parts.runs) < n_controls:
        if n_threads is None:
            n_threads = thread_count(_PERMUTATION_BYTES_PER_SLOT * min(chunk, max(n, 1)), fixed_bytes=8 * n,
                                     n_blocks=-(-n // chunk), purpose="successor matrix permutations")  # fmt: skip
        for r in range(len(parts.runs), n_controls):
            new_runs.append(ctx.control_run(r, block, chunk, seed, n_threads))
    if new_runs:
        parts = dataclasses.replace(parts, runs=parts.runs + tuple(new_runs))
    return successor_matrix_from_parts(parts, n_controls)


def successor_matrix_from_parts(parts: SuccessionParts, n_controls: int) -> SuccessorMatrix:
    """The successor matrix with `n_controls` permutations from `parts` that hold at least that
    many (`SuccessionParts`): no ion is looked at, only the first `n_controls` runs are taken."""
    if n_controls < 2:
        _check_parameters(n_controls, 1, 0, 1, 2)
    if len(parts.runs) < n_controls:
        raise ValueError(f"parts hold {len(parts.runs)} permutations, {n_controls} asked for")
    (min_singles, all_events, big_multiplicity, window, block, partner_window, n_bootstrap, _bootstrap_block,
     seed) = parts.settings  # fmt: skip
    K = len(parts.class_names)
    total, reps = parts.total, parts.reps
    runs = np.zeros((n_controls, 3, K * K))
    for r in range(n_controls):
        runs[r] = parts.runs[r]
    result = _assemble(total, reps, runs, K)
    pooled = _assemble(total.sum(axis=-1, keepdims=True), reps.sum(axis=-1, keepdims=True),
                       runs.sum(axis=-1, keepdims=True), 1)
    baseline = {q: Baseline(*(float(getattr(pooled[q], f)[0, 0]) for f in ("value", "control", "excess", "err", "z")))
                for q in QUANTITIES}
    direction = {}
    for q in DIRECTION_QUANTITIES:
        diff = _antisym(result[q].value)
        err2 = _var(_antisym(result["_reps"][q]))
        if q in ("gap", "next"):
            err2 = err2 + _var(_antisym(result["_runs"][q]))
        err = np.sqrt(err2)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(err > 0, diff / err, np.nan)
        direction[q] = DirectionDifference(diff, err, z)
    total_w = total[0].sum()
    with_partner = total[5].sum()
    return SuccessorMatrix(
        class_names=parts.class_names, class_species=parts.class_species, all_events=all_events,
        count=result["count"], gap=result["gap"], next=result["next"], d_lt2=result["d_lt2"],
        d_lt5=result["d_lt5"], direction=direction, baseline=baseline, n_events=parts.n_events,
        n_single_events=parts.n_single_events, n_single_events_per_class=parts.n_single_events_per_class,
        n_pairs_excluded_big=parts.n_pairs_excluded_big, n_pairs_without_partner=float(total_w - with_partner),
        parameters={"min_singles": min_singles, "all_events": all_events, "big_multiplicity": big_multiplicity,
                    "window": window, "block": block, "n_controls": n_controls, "partner_window": partner_window,
                    "n_bootstrap": n_bootstrap, "bootstrap_block": parts.bootstrap_block, "seed": seed},
        parts=parts,
    )


def _check_parameters(n_controls, block, window, partner_window, n_bootstrap):
    if n_controls < 2:
        raise ValueError(
            f"n_controls must be at least 2, got {n_controls}: the spread of the control over its "
            "permutations enters the error and cannot be estimated from one, the error would come "
            "out too small"
        )
    if block < 1 or window < 0 or partner_window < 1 or n_bootstrap < 2:
        raise ValueError("block and partner_window must be >= 1, window >= 0, n_bootstrap >= 2")


def _settings(min_singles, all_events, big_multiplicity, window, block, partner_window, n_bootstrap, bootstrap_block,
              seed) -> tuple:  # fmt: skip
    """Every parameter of `successor_matrix` but `n_controls`, as `SuccessionParts.settings`."""
    return (min_singles, all_events, big_multiplicity, window, block, partner_window, n_bootstrap, bootstrap_block,
            seed)  # fmt: skip


def _slot_of(species_index, n_species):
    """Slot in the class table: the species index itself, `n_species` for unranged ions (-1),
    `n_species + 1` for ambiguous ones (-2; issue #85)."""
    return np.where(species_index >= 0, species_index, np.where(species_index == -1, n_species, n_species + 1))


def _prepare(species_index, species_names, event, raw_pslep, det_x, det_y, *, min_singles, all_events,
             big_multiplicity, window, partner_window, cancel, n_threads=None):  # fmt: skip
    """The events, gaps and classes (`_Context`), and the counts the result reports.

    In blocks of `_PREPARE_BLOCK` events on `n_threads` threads (None: from the free memory;
    follow-up of issue #68): every per-event array is gathered from the ions of the event's first
    ion (`starts`) block by block into its own slice, the forward-filled pslep is looked for per
    block of whole events, and the counts are whole numbers added in block order -- the same
    arrays and numbers as one pass over all events."""
    event = np.asarray(event)
    species_index = np.asarray(species_index)
    raw_pslep = np.asarray(raw_pslep)
    n_species = len(species_names)
    if species_index.size and species_index.max() >= n_species:
        raise ValueError(f"species_index has values >= the {n_species} species named")
    idx_dtype = np.int32 if event.size < np.iinfo(np.int32).max else np.int64
    starts, sizes = event_starts(event, dtype=idx_dtype)
    n = starts.size
    blocks = [(a, min(a + _PREPARE_BLOCK, n)) for a in range(0, n, _PREPARE_BLOCK)]
    if n_threads is None:
        n_threads = thread_count(_PREPARE_BYTES_PER_EVENT * min(_PREPARE_BLOCK, max(n, 1)), n_blocks=len(blocks),
                                 purpose="successor matrix events")  # fmt: skip
    pslep = np.empty(n, dtype=np.uint32)
    first_sp = np.empty(n, dtype=np.int32)
    gather_positions = not all_events
    xe = np.empty(n, dtype=np.float32) if gather_positions else None
    ye = np.empty(n, dtype=np.float32) if gather_positions else None
    single = sizes == 1

    def gather(block):
        """The block's per-event fields, the forward-filled check and its single events' species."""
        a, b = block
        first = starts[a:b]
        lo, hi = int(first[0]), int(starts[b]) if b < n else raw_pslep.size
        if _later_ions_nonzero(raw_pslep, first, lo, hi):
            raise ValueError(FORWARD_FILLED_PSLEP)
        pslep[a:b] = raw_pslep[first].astype(np.uint32)
        sp = species_index[first].astype(np.int32)
        sp = _slot_of(sp, n_species).astype(np.int32)
        first_sp[a:b] = sp
        if gather_positions:
            xe[a:b] = np.asarray(det_x[first], dtype=np.float32)
            ye[a:b] = np.asarray(det_y[first], dtype=np.float32)
        return np.bincount(sp[single[a:b]], minlength=n_species + 2)

    # --- classes ---
    counts = np.zeros(n_species + 2, dtype=np.intp)
    for block_counts in ordered_map(gather, blocks, n_threads, cancel):
        counts += block_counts
    norm = _normalized_gaps(pslep, window, n_threads, cancel)
    kept = [int(s) for s in np.argsort(-counts[:n_species], kind="stable") if counts[s] >= min_singles]
    lut = np.full(n_species + 2, -1, dtype=np.int16)
    class_names, class_species = [], []
    for k, s in enumerate(kept):
        lut[s] = k
        class_names.append(str(species_names[s]))
        class_species.append([s])
    if all_events:
        in_scope = np.repeat(sizes < big_multiplicity, sizes)
        sp_scope = species_index[in_scope]
        present = np.bincount(_slot_of(sp_scope, n_species), minlength=n_species + 2) > 0
        del in_scope, sp_scope
    else:
        present = counts > 0
    rare = [s for s in range(n_species) if present[s] and s not in kept]
    if rare:
        lut[rare] = len(class_names)
        class_names.append("other")
        class_species.append(rare)
    if present[n_species]:
        lut[n_species] = len(class_names)
        class_names.append("unranged")
        class_species.append([])
    if present[n_species + 1]:
        lut[n_species + 1] = len(class_names)
        class_names.append("ambiguous")
        class_species.append([])
    K = len(class_names)
    cls_ev = np.empty(n, dtype=np.int16)

    def classify(block):
        a, b = block
        cls_ev[a:b] = np.where(single[a:b], lut[first_sp[a:b]], -1).astype(np.int16)
        return np.bincount(cls_ev[a:b][cls_ev[a:b] >= 0], minlength=K)

    n_single_per_class = np.zeros(K, dtype=np.intp)
    for block_counts in ordered_map(classify, blocks, n_threads, cancel):
        n_single_per_class += block_counts
    first_sp = None  # 4 bytes per event, not needed any more

    ctx = _Context(
        n=n, K=K, starts=starts, sizes=sizes, pslep=pslep, norm=norm, cls_ev=cls_ev, lut=lut,
        n_species=n_species, species_index=species_index, det_x=det_x, det_y=det_y,
        all_events=all_events, big=big_multiplicity, partner_window=partner_window, cancel=cancel,
        xe=xe, ye=ye, n_threads=n_threads,
    )
    is_big = sizes >= big_multiplicity
    info = {
        "class_names": class_names, "class_species": class_species, "n_single_events": int(single.sum()),
        "n_single_events_per_class": n_single_per_class, "n_pairs_excluded_big": int((is_big[:-1] | is_big[1:]).sum()),
    }  # fmt: skip
    return ctx, info


def _data_pass(ctx, bblock, chunk, seed, n_bootstrap, n_threads=1):
    """The data with the partner control: the block sums, their totals and bootstrap replicates.

    Chunk `ci` of slots draws its partners from its own generator (`[seed, 2, ci]`), so the chunks
    run on `n_threads` threads; their sums per (bootstrap block, cell) are added in chunk order, as
    one chunk after the other adds them -- bit-identical (follow-up of issue #68)."""
    n, K = ctx.n, ctx.K
    n_slots = max(n - 1, 0)
    n_bb = -(-n_slots // bblock)
    ctx.prepare_partner()
    sums = np.zeros((_N_COLS, n_bb, K * K))
    # as `ctx.pairs(None, ...)`: the slots of the chunk and the first event of the next one
    grid = [(c0, min(c0 + chunk, n)) for c0 in range(0, n, chunk)] if n >= 2 else []

    def chunk_sums(ci):
        c0, c1 = grid[ci]
        k, ca, cb, ea, eb, ia, d, w, gap, nxt = ctx._chunk_pairs(np.arange(c0, min(c1 + 1, n)), c0)
        dp = ctx.partner(ea, eb, ia, cb, np.random.default_rng([seed, 2, ci]))
        ok = np.isfinite(dp)
        v = np.where(ok, w, 0.0)
        cols = [w, w * gap, w * nxt, w * (d < 2), w * (d < 5), v, v * (d < 2), v * (d < 5),
                v * (ok & (dp < 2)), v * (ok & (dp < 5))]
        return _block_sums(k // bblock, ca * K + cb, cols, K)

    for found in ordered_map(chunk_sums, range(len(grid)), n_threads, ctx.cancel):
        if found is not None:
            b0, b1, parts = found
            for c, part in enumerate(parts):
                sums[c, b0:b1] += part
    ctx.drop_partner()

    # bootstrap replicates of the totals
    total = sums.sum(axis=1)
    if n_bb:
        rng = np.random.default_rng([seed, 3])
        weights = np.stack([np.bincount(rng.integers(0, n_bb, n_bb), minlength=n_bb) for _ in range(n_bootstrap)])
        mat = np.ascontiguousarray(sums.transpose(1, 0, 2).reshape(n_bb, _N_COLS * K * K))
        reps = (weights.astype(np.float64) @ mat).reshape(n_bootstrap, _N_COLS, K * K)
    else:
        reps = np.zeros((n_bootstrap, _N_COLS, K * K))
    return total, reps


# --- helpers ---------------------------------------------------------------------------------


def _normalized_gaps(pslep: np.ndarray, window: int, n_threads: int = 1, cancel=None) -> np.ndarray:
    """pslep / its mean over [k - window, k + window] (clipped at the ends), float32. The running
    sum is one pass; the chunks then run on `n_threads` threads, each element from that sum alone."""
    n = pslep.size
    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out
    c = np.zeros(n + 1)
    np.cumsum(pslep, dtype=np.float64, out=c[1:])

    def normalize(lo_k):
        k = np.arange(lo_k, min(lo_k + _CHUNK_SLOTS, n))
        lo = np.clip(k - window, 0, n)
        hi = np.clip(k + window + 1, 0, n)
        mean = (c[hi] - c[lo]) / (hi - lo)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[k] = np.where(mean > 0, pslep[k] / mean, np.nan)

    for _ in ordered_map(normalize, range(0, n, _CHUNK_SLOTS), n_threads, cancel):
        pass
    return out


def _block_permutation(keys: np.ndarray, block: int) -> np.ndarray:
    """`np.lexsort((keys, np.arange(keys.size) // block))`: the positions ordered by their block,
    and by key within it -- from a stable argsort of the keys reshaped to one row per block (issue
    #68; 3.6 times as fast on a million keys). Both sorts are stable, so equal keys within a
    block keep their order in either: the same permutation for every input."""
    n = keys.size
    n_full = n // block
    out = np.empty(n, dtype=np.intp)
    if n_full:
        rows = np.argsort(keys[: n_full * block].reshape(n_full, block), axis=1, kind="stable")
        rows += (np.arange(n_full, dtype=np.intp) * block)[:, None]
        out[: n_full * block] = rows.ravel()
    if n_full * block < n:
        out[n_full * block :] = n_full * block + np.argsort(keys[n_full * block :], kind="stable")
    return out


def _block_sums(bb, cell, cols, K):
    """Each column summed per (bootstrap block, cell): `(b0, b1, parts)`, `parts[c]` of shape
    `(b1 - b0, K*K)` for the blocks `b0:b1` of `sums` (n_cols, n_blocks, K*K); None for no pair."""
    if bb.size == 0:
        return None
    b0, b1 = int(bb.min()), int(bb.max()) + 1
    flat = (bb - b0) * (K * K) + cell
    size = (b1 - b0) * K * K
    return b0, b1, [np.bincount(flat, weights=col, minlength=size).reshape(b1 - b0, K * K) for col in cols]


def _var(a):
    """Variance over the first axis, ignoring NaN (ddof 1; NaN where fewer than two values, 0 for
    a single row), without warnings for empty cells."""
    if a.shape[0] <= 1:
        return np.zeros(a.shape[1:])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanvar(a, axis=0, ddof=1)


def _nanmean(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=0)


def _antisym(a):
    return a - np.swapaxes(a, -1, -2)


def _means(t):
    """Cell values from summed columns `t` (..., n_cols, cells)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        w, v = t[..., 0, :], t[..., 5, :]
        return {
            "count": w,
            "gap": t[..., 1, :] / w,
            "next": t[..., 2, :] / w,
            "d_lt2": t[..., 3, :] / w,
            "d_lt5": t[..., 4, :] / w,
            "p2": t[..., 8, :] / v,
            "p5": t[..., 9, :] / v,
            "x2": (t[..., 6, :] - t[..., 8, :]) / v,
            "x5": (t[..., 7, :] - t[..., 9, :]) / v,
        }


def _assemble(total, reps, runs, K):
    """CellQuantity per quantity from the data totals, bootstrap replicates and control runs."""
    shape = (K, K)
    obs, rep = _means(total), _means(reps)
    with np.errstate(invalid="ignore", divide="ignore"):
        ctrl = {"count": runs[:, 0], "gap": runs[:, 1] / runs[:, 0], "next": runs[:, 2] / runs[:, 0]}
    out = {"_reps": {}, "_runs": {}}
    for q in ("count", "gap", "next"):
        c_mean = _nanmean(ctrl[q])
        err = np.sqrt(_var(rep[q]) + _var(ctrl[q]))
        exc = obs[q] - c_mean
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(err > 0, exc / err, np.nan)
        out[q] = CellQuantity(obs[q].reshape(shape), c_mean.reshape(shape), exc.reshape(shape), err.reshape(shape),
                              z.reshape(shape))
        out["_reps"][q] = rep[q].reshape((rep[q].shape[0], *shape))
        out["_runs"][q] = ctrl[q].reshape((ctrl[q].shape[0], *shape))
    for q, p, x in (("d_lt2", "p2", "x2"), ("d_lt5", "p5", "x5")):
        err = np.sqrt(_var(rep[x]))
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(err > 0, obs[x] / err, np.nan)
        out[q] = CellQuantity(obs[q].reshape(shape), obs[p].reshape(shape), obs[x].reshape(shape), err.reshape(shape),
                              z.reshape(shape))
        out["_reps"][q] = rep[q].reshape((rep[q].shape[0], *shape))
    return out


@dataclass
class _Context:
    """The per-event arrays and the pair generation shared by data and controls."""

    n: int
    K: int
    starts: np.ndarray
    sizes: np.ndarray
    pslep: np.ndarray
    norm: np.ndarray
    cls_ev: np.ndarray
    lut: np.ndarray
    n_species: int
    species_index: np.ndarray
    det_x: np.ndarray
    det_y: np.ndarray
    all_events: bool
    big: int
    partner_window: int
    cancel: threading.Event | None
    xe: np.ndarray | None = None
    ye: np.ndarray | None = None
    positions: list | None = None
    n_threads: int = 1  # for `prepare_partner`

    def __post_init__(self):
        if not self.all_events and self.xe is None:
            self.xe = np.asarray(self.det_x[self.starts], dtype=np.float32)
            self.ye = np.asarray(self.det_y[self.starts], dtype=np.float32)

    def ion_class(self, ion):
        sp = self.species_index[ion]
        return self.lut[_slot_of(sp, self.n_species)]

    def _order(self, run, c0, c1, seed):
        if run is None:
            return np.arange(c0, c1)
        r, block = run
        rng = np.random.default_rng([seed, 1, r, c0 // block])
        keys = rng.random(c1 - c0)
        return c0 + _block_permutation(keys, block)

    def control_run(self, r, block, chunk, seed, n_threads=1):
        """Permutation `r` of the order control: per cell the count, weight * gap and weight *
        next summed over the pairs of the permuted order, `(3, K*K)`. With `n_threads > 1` the
        orders of all chunks are drawn on a thread pool first (8 bytes per event), then the
        chunks are paired and counted on it; the counts are added in chunk order, as the
        one-thread loop over `pairs` does -- bit-identical."""
        K = self.K
        out = np.zeros((3, K * K))
        if n_threads <= 1 or self.n < 2:
            for _k, ca, cb, _ea, _eb, _ia, _d, w, gap, nxt in self.pairs((r, block), chunk, seed):
                cell = ca * K + cb
                for c, col in enumerate((w, w * gap, w * nxt)):
                    out[c] += np.bincount(cell, weights=col, minlength=K * K)
            return out
        n = self.n
        grid = [(c0, min(c0 + chunk, n)) for c0 in range(0, n, chunk)]
        orders = list(ordered_map(lambda g: self._order((r, block), g[0], g[1], seed), grid, n_threads, self.cancel))

        def count(i):
            c0, c1 = grid[i]
            # as `pairs`: the chunk's order and the first event of the next chunk's
            seq = orders[i] if c1 >= n else np.concatenate([orders[i], orders[i + 1][:1]])
            _k, ca, cb, _ea, _eb, _ia, _d, w, gap, nxt = self._chunk_pairs(seq, c0)
            cell = ca * K + cb
            return [np.bincount(cell, weights=col, minlength=K * K) for col in (w, w * gap, w * nxt)]

        for counted in ordered_map(count, range(len(grid)), n_threads, self.cancel):
            for c in range(3):
                out[c] += counted[c]
        return out

    def pairs(self, run, chunk, seed):
        """Per chunk of slots: (slot, class A, class B, event A, event B, ion A, distance, weight,
        gap, next) in the order `run` (None: data; (r, block): permutation)."""
        n = self.n
        if n < 2:
            return
        prev = self._order(run, 0, min(chunk, n), seed)
        c0 = 0
        while True:
            if self.cancel is not None and self.cancel.is_set():
                raise Cancelled()
            c1 = c0 + prev.size
            if c1 < n:
                cur = self._order(run, c1, min(c1 + chunk, n), seed)
                seq = np.concatenate([prev, cur[:1]])
            else:
                cur, seq = None, prev
            yield self._chunk_pairs(seq, c0)
            if cur is None:
                return
            prev, c0 = cur, c1

    def _chunk_pairs(self, seq, k0):
        a, b = seq[:-1], seq[1:]
        if not self.all_events:
            ca, cb = self.cls_ev[a], self.cls_ev[b]
            loc = np.flatnonzero((ca >= 0) & (cb >= 0))
            ea, eb = a[loc], b[loc]
            d = np.hypot(self.xe[ea].astype(np.float64) - self.xe[eb], self.ye[ea].astype(np.float64) - self.ye[eb])
            k = k0 + loc
            ia = self.starts[ea].astype(np.int64)
            w = np.ones(loc.size)
            ca, cb = ca[loc].astype(np.int64), cb[loc].astype(np.int64)
        else:
            ma, mb = self.sizes[a], self.sizes[b]
            keep = (ma < self.big) & (mb < self.big)
            loc = np.flatnonzero(keep)
            a, b, ma, mb = a[loc], b[loc], ma[loc], mb[loc]
            parts = []
            for i in range(int(ma.max(initial=0))):
                for j in range(int(mb.max(initial=0))):
                    sel = np.flatnonzero((ma > i) & (mb > j))
                    if sel.size:
                        parts.append((sel, self.starts[a[sel]].astype(np.int64) + i,
                                      self.starts[b[sel]].astype(np.int64) + j))
            if parts:
                sel = np.concatenate([p[0] for p in parts])
                ia = np.concatenate([p[1] for p in parts])
                ib = np.concatenate([p[2] for p in parts])
            else:
                sel = ia = ib = np.empty(0, np.int64)
            ea, eb = a[sel], b[sel]
            k = k0 + loc[sel]
            w = 1.0 / (ma[sel].astype(np.float64) * mb[sel])
            ca, cb = self.ion_class(ia).astype(np.int64), self.ion_class(ib).astype(np.int64)
            dx = np.asarray(self.det_x[ia], dtype=np.float64) - np.asarray(self.det_x[ib], dtype=np.float64)
            dy = np.asarray(self.det_y[ia], dtype=np.float64) - np.asarray(self.det_y[ib], dtype=np.float64)
            d = np.hypot(dx, dy)
        gap = self.norm[k + 1].astype(np.float64)
        nxt = (self.pslep[k + 1] == 1).astype(np.float64)
        return k, ca, cb, ea, eb, ia, d, w, gap, nxt

    def prepare_partner(self):
        """Sorted indices per class: single events (default) or ions of events below `big`.

        Single events: per block of events (on `n_threads` threads) a stable argsort of the classes,
        whose part for a class lists the block's events of that class in ascending order; the parts
        joined in block order are the class's events in ascending order -- the same arrays as the
        sorted positions of a stable argsort over all events."""
        if not self.all_events:
            n, K = self.cls_ev.size, self.K
            dtype = self.starts.dtype

            def per_class(a):
                block = self.cls_ev[a : a + _PREPARE_BLOCK]
                order = np.argsort(block, kind="stable")
                bounds = np.searchsorted(block[order], np.arange(K + 1))
                return [(order[bounds[c] : bounds[c + 1]] + a).astype(dtype) for c in range(K)]

            parts = list(ordered_map(per_class, range(0, n, _PREPARE_BLOCK), self.n_threads, self.cancel))
            self.positions = [np.concatenate([p[c] for p in parts]) if parts else np.empty(0, dtype)
                              for c in range(K)]  # fmt: skip
            return
        per_class = [[] for _ in range(self.K)]
        n_ions = self.species_index.size
        sizes_ion_ok = None
        for lo in range(0, n_ions, _CHUNK_SLOTS * 4):
            hi = min(lo + _CHUNK_SLOTS * 4, n_ions)
            ion = np.arange(lo, hi)
            ev = np.searchsorted(self.starts, ion, side="right") - 1
            sizes_ion_ok = self.sizes[ev] < self.big
            c = self.ion_class(ion)
            for k in range(self.K):
                per_class[k].append(ion[(c == k) & sizes_ion_ok].astype(self.starts.dtype))
        self.positions = [np.concatenate(p) if p else np.empty(0, self.starts.dtype) for p in per_class]

    def drop_partner(self):
        self.positions = None

    def partner(self, ea, eb, ia, cb, rng):
        """Distance from the first ion to an ion of class `cb` from a random event within
        ±partner_window events of `ea`, not `ea` or `eb` itself; NaN where none is found."""
        n, W = self.n, self.partner_window
        d = np.full(ea.size, np.nan)
        if not self.all_events:
            lo, hi = np.clip(ea - W, 0, n - 1), np.clip(ea + W, 0, n - 1)
            xa, ya = self.xe[ea].astype(np.float64), self.ye[ea].astype(np.float64)
            xs, ys = self.xe, self.ye
        else:
            e_lo, e_hi = np.clip(ea - W, 0, n - 1), np.clip(ea + W, 0, n - 1)
            lo = self.starts[e_lo].astype(np.int64)
            hi = self.starts[e_hi].astype(np.int64) + self.sizes[e_hi] - 1
            xa = np.asarray(self.det_x[ia], dtype=np.float64)
            ya = np.asarray(self.det_y[ia], dtype=np.float64)
            xs, ys = self.det_x, self.det_y
        for c in range(self.K):
            sel = np.flatnonzero(cb == c)
            pos = self.positions[c]
            if sel.size == 0 or pos.size == 0:
                continue
            first = np.searchsorted(pos, lo[sel], side="left")
            cnt = np.searchsorted(pos, hi[sel], side="right") - first
            todo = cnt > 0
            for _ in range(_PARTNER_TRIES):
                s = np.flatnonzero(todo)
                if s.size == 0:
                    break
                j = pos[first[s] + (rng.random(s.size) * cnt[s]).astype(np.int64)].astype(np.int64)
                ev = j if not self.all_events else np.searchsorted(self.starts, j, side="right") - 1
                good = (ev != ea[sel[s]]) & (ev != eb[sel[s]])
                g = s[good]
                jj = j[good]
                d[sel[g]] = np.hypot(xa[sel[g]] - np.asarray(xs[jj], dtype=np.float64),
                                     ya[sel[g]] - np.asarray(ys[jj], dtype=np.float64))
                todo[g] = False
        return d
