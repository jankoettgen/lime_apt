"""Frozen copy of `lime_apt.analysis.succession` as of commit 2fba5d0 (before the follow-up of issue
#68 put its data pass and event preparation on threads), the reference the successor matrix tests
compare against bit for bit. `event_starts` (`core.pairs`) and `_require_raw_pslep`
(`analysis.detector`) are frozen with it, verbatim; the pool (`core.threads.ordered_map`) is the
package's, and the tests run this copy on one thread. Not a test module (no `test_` prefix).
"""

from __future__ import annotations

import dataclasses
import threading
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from lime_apt.core.pairs import Cancelled
from lime_apt.core.threads import ordered_map, thread_count

# --- frozen from core.pairs and analysis.detector (commit 2fba5d0) ---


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


def _require_raw_pslep(raw_pslep: np.ndarray, starts: np.ndarray) -> None:
    """Reject a forward-filled `pslep`.

    The raw field is nonzero only on an event's first ion (CONTRIBUTING.md, "Code conventions"); the forward-filled variant used for binning ions by pulse gap
    (`analysis.correlation._forward_fill_first_ion`) repeats that value on every later ion
    of a multiple event. Only the raw one gives each event's gap to its predecessor
    unambiguously, so the forward-filled one is refused here rather than silently
    accepted -- with multiple events present it always has a nonzero later ion.
    """
    later_ion = np.ones(raw_pslep.size, dtype=bool)
    later_ion[starts] = False
    if np.any(raw_pslep[later_ion] != 0):
        raise ValueError(
            "raw_pslep must be the raw pslep field (nonzero only on an event's first ion), "
            "not a forward-filled copy"
        )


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
    lists the species indices in class `k` (empty for "unranged")."""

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

    Per-ion inputs: `species_index` (as from `lime_apt.io.rrng.assign_species`; negative =
    unranged or ambiguous), `event` (event index, CONTRIBUTING.md, "Code conventions"),
    `raw_pslep` (the raw field, nonzero only on an event's first ion -- a forward-filled one is
    refused with `ValueError`), `det_x`, `det_y` (mm). `species_names` names the species indices.

    `cancel` is a `threading.Event`; when it is set, the next chunk of slots raises
    `lime_apt.core.pairs.Canceled`.

    `parts`, the `SuccessorMatrix.parts` of an earlier call with the same inputs and settings
    (all but `n_controls`), skips the data pass and computes only the permutations it does not
    hold yet (issue #68); the result is bit-identical to a computation without it. The
    permutations run their chunks on `n_threads` threads (None: from the free memory,
    `lime_apt.core.threads.thread_count`), counted in chunk order.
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
    )  # fmt: skip
    n = ctx.n
    # whole permutation blocks per chunk; smaller chunks for all events (several ion pairs per slot)
    chunk_slots = _CHUNK_SLOTS // 4 if all_events else _CHUNK_SLOTS
    chunk = -(-chunk_slots // block) * block

    if parts is None:
        n_slots = max(n - 1, 0)
        bblock = bootstrap_block or max(1000, -(-n_slots // _MAX_BOOTSTRAP_BLOCKS))
        total, reps = _data_pass(ctx, bblock, chunk, seed, n_bootstrap)
        parts = SuccessionParts(
            settings, info["class_names"], info["class_species"], total, reps, int(n), info["n_single_events"],
            info["n_single_events_per_class"], info["n_pairs_excluded_big"], bblock,
        )  # fmt: skip

    # order control: only the permutations not computed yet
    new_runs = []
    if len(parts.runs) < n_controls:
        if n_threads is None:
            n_threads = thread_count(_PERMUTATION_BYTES_PER_SLOT * min(chunk, max(n, 1)), fixed_bytes=8 * n,
                                     purpose="successor matrix permutations")  # fmt: skip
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


def _prepare(species_index, species_names, event, raw_pslep, det_x, det_y, *, min_singles, all_events,
             big_multiplicity, window, partner_window, cancel):  # fmt: skip
    """The events, gaps and classes (`_Context`), and the counts the result reports."""
    event = np.asarray(event)
    species_index = np.asarray(species_index)
    raw_pslep = np.asarray(raw_pslep)
    n_species = len(species_names)
    if species_index.size and species_index.max() >= n_species:
        raise ValueError(f"species_index has values >= the {n_species} species named")
    idx_dtype = np.int32 if event.size < np.iinfo(np.int32).max else np.int64
    starts, sizes = event_starts(event, dtype=idx_dtype)
    _require_raw_pslep(raw_pslep, starts)
    n = starts.size
    pslep = raw_pslep[starts].astype(np.uint32)
    norm = _normalized_gaps(pslep, window)
    first_sp = species_index[starts].astype(np.int32)
    first_sp[first_sp < 0] = n_species

    # --- classes ---
    single = sizes == 1
    counts = np.bincount(first_sp[single], minlength=n_species + 1)
    kept = [int(s) for s in np.argsort(-counts[:n_species], kind="stable") if counts[s] >= min_singles]
    lut = np.full(n_species + 1, -1, dtype=np.int16)
    class_names, class_species = [], []
    for k, s in enumerate(kept):
        lut[s] = k
        class_names.append(str(species_names[s]))
        class_species.append([s])
    if all_events:
        in_scope = np.repeat(sizes < big_multiplicity, sizes)
        sp_scope = species_index[in_scope]
        present = np.bincount(np.where(sp_scope < 0, n_species, sp_scope), minlength=n_species + 1) > 0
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
    K = len(class_names)
    cls_ev = np.where(single, lut[first_sp], -1).astype(np.int16) if n else np.empty(0, np.int16)
    n_single_per_class = np.bincount(cls_ev[cls_ev >= 0], minlength=K)
    del first_sp

    ctx = _Context(
        n=n, K=K, starts=starts, sizes=sizes, pslep=pslep, norm=norm, cls_ev=cls_ev, lut=lut,
        n_species=n_species, species_index=species_index, det_x=det_x, det_y=det_y,
        all_events=all_events, big=big_multiplicity, partner_window=partner_window, cancel=cancel,
    )
    is_big = sizes >= big_multiplicity
    info = {
        "class_names": class_names, "class_species": class_species, "n_single_events": int(single.sum()),
        "n_single_events_per_class": n_single_per_class, "n_pairs_excluded_big": int((is_big[:-1] | is_big[1:]).sum()),
    }  # fmt: skip
    return ctx, info


def _data_pass(ctx, bblock, chunk, seed, n_bootstrap):
    """The data with the partner control: the block sums, their totals and bootstrap replicates."""
    n, K = ctx.n, ctx.K
    n_slots = max(n - 1, 0)
    n_bb = -(-n_slots // bblock)
    ctx.prepare_partner()
    sums = np.zeros((_N_COLS, n_bb, K * K))
    for ci, (k, ca, cb, ea, eb, ia, d, w, gap, nxt) in enumerate(ctx.pairs(None, chunk, seed)):
        dp = ctx.partner(ea, eb, ia, cb, np.random.default_rng([seed, 2, ci]))
        ok = np.isfinite(dp)
        v = np.where(ok, w, 0.0)
        cols = [w, w * gap, w * nxt, w * (d < 2), w * (d < 5), v, v * (d < 2), v * (d < 5),
                v * (ok & (dp < 2)), v * (ok & (dp < 5))]
        _add_block_sums(sums, k // bblock, ca * K + cb, cols, K)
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


def _normalized_gaps(pslep: np.ndarray, window: int) -> np.ndarray:
    """pslep / its mean over [k - window, k + window] (clipped at the ends), float32."""
    n = pslep.size
    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out
    c = np.zeros(n + 1)
    np.cumsum(pslep, dtype=np.float64, out=c[1:])
    for lo_k in range(0, n, _CHUNK_SLOTS):
        k = np.arange(lo_k, min(lo_k + _CHUNK_SLOTS, n))
        lo = np.clip(k - window, 0, n)
        hi = np.clip(k + window + 1, 0, n)
        mean = (c[hi] - c[lo]) / (hi - lo)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[k] = np.where(mean > 0, pslep[k] / mean, np.nan)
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


def _add_block_sums(sums, bb, cell, cols, K):
    """Add each column, per (bootstrap block, cell), into `sums` (n_cols, n_blocks, K*K)."""
    if bb.size == 0:
        return
    b0, b1 = int(bb.min()), int(bb.max()) + 1
    flat = (bb - b0) * (K * K) + cell
    size = (b1 - b0) * K * K
    for c, col in enumerate(cols):
        sums[c, b0:b1] += np.bincount(flat, weights=col, minlength=size).reshape(b1 - b0, K * K)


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

    def __post_init__(self):
        if not self.all_events:
            self.xe = np.asarray(self.det_x[self.starts], dtype=np.float32)
            self.ye = np.asarray(self.det_y[self.starts], dtype=np.float32)

    def ion_class(self, ion):
        sp = self.species_index[ion]
        return self.lut[np.where(sp < 0, self.n_species, sp)]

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
        """Sorted indices per class: single events (default) or ions of events below `big`."""
        if not self.all_events:
            order = np.argsort(self.cls_ev, kind="stable")
            bounds = np.searchsorted(self.cls_ev[order], np.arange(self.K + 1))
            self.positions = [np.sort(order[bounds[c]:bounds[c + 1]]).astype(self.starts.dtype)
                              for c in range(self.K)]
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
