"""Successor matrix on threads, with only new permutations computed (issue #68, phase 2).

The order of a permutation comes from a stable argsort per block row instead of `np.lexsort`,
the chunks of a permutation run on a thread pool, counted in chunk order, and a matrix for
another number of permutations reuses the data pass and the permutations already computed
(`SuccessionParts`). None of it may change the result by a single bit: compared, with
`np.array_equal` (NaN equal to NaN), against a frozen copy of `successor_matrix` before #68
(`_old_successor_matrix`, ordering with `np.lexsort`), for 1, 2 and 8 threads and several chunk
sizes. The view assigns the species once per range assignment and keeps it as int16.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence

import frozen_succession as F
import numpy as np
import pytest
from test_succession import _independent

from lime_apt.analysis import succession as S
from lime_apt.core.pairs import Cancelled


class _OldContext(F._Context):
    """`_Context` with the order of a permutation as before issue #68."""

    def _order(self, run, c0, c1, seed):
        if run is None:
            return np.arange(c0, c1)
        r, block = run
        rng = np.random.default_rng([seed, 1, r, c0 // block])
        keys = rng.random(c1 - c0)
        return c0 + np.lexsort((keys, np.arange(c1 - c0) // block))


def _old_successor_matrix(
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
) -> F.SuccessorMatrix:
    """`successor_matrix` before issue #68 (frozen copy; the order control from `np.lexsort`)."""
    if n_controls < 2:
        raise ValueError(
            f"n_controls must be at least 2, got {n_controls}: the spread of the control over its "
            "permutations enters the error and cannot be estimated from one, the error would come "
            "out too small"
        )
    if block < 1 or window < 0 or partner_window < 1 or n_bootstrap < 2:
        raise ValueError("block and partner_window must be >= 1, window >= 0, n_bootstrap >= 2")
    event = np.asarray(event)
    species_index = np.asarray(species_index)
    raw_pslep = np.asarray(raw_pslep)
    n_species = len(species_names)
    if species_index.size and species_index.max() >= n_species:
        raise ValueError(f"species_index has values >= the {n_species} species named")
    idx_dtype = np.int32 if event.size < np.iinfo(np.int32).max else np.int64
    starts, sizes = F.event_starts(event, dtype=idx_dtype)
    F._require_raw_pslep(raw_pslep, starts)
    n = starts.size
    pslep = raw_pslep[starts].astype(np.uint32)
    norm = F._normalized_gaps(pslep, window)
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

    ctx = _OldContext(
        n=n, K=K, starts=starts, sizes=sizes, pslep=pslep, norm=norm, cls_ev=cls_ev, lut=lut,
        n_species=n_species, species_index=species_index, det_x=det_x, det_y=det_y,
        all_events=all_events, big=big_multiplicity, partner_window=partner_window, cancel=cancel,
    )
    n_slots = max(n - 1, 0)
    bblock = bootstrap_block or max(1000, -(-n_slots // F._MAX_BOOTSTRAP_BLOCKS))
    n_bb = -(-n_slots // bblock)
    # whole permutation blocks per chunk; smaller chunks for all events (several ion pairs per slot)
    chunk_slots = F._CHUNK_SLOTS // 4 if all_events else F._CHUNK_SLOTS
    chunk = -(-chunk_slots // block) * block

    # data, with the partner control
    ctx.prepare_partner()
    sums = np.zeros((F._N_COLS, n_bb, K * K))
    is_big = sizes >= big_multiplicity
    excluded = int((is_big[:-1] | is_big[1:]).sum())
    for ci, (k, ca, cb, ea, eb, ia, d, w, gap, nxt) in enumerate(ctx.pairs(None, chunk, seed)):
        dp = ctx.partner(ea, eb, ia, cb, np.random.default_rng([seed, 2, ci]))
        ok = np.isfinite(dp)
        v = np.where(ok, w, 0.0)
        cols = [w, w * gap, w * nxt, w * (d < 2), w * (d < 5), v, v * (d < 2), v * (d < 5),
                v * (ok & (dp < 2)), v * (ok & (dp < 5))]
        F._add_block_sums(sums, k // bblock, ca * K + cb, cols, K)
    ctx.drop_partner()

    # order control
    runs = np.zeros((n_controls, 3, K * K))
    for r in range(n_controls):
        for k, ca, cb, _ea, _eb, _ia, _d, w, gap, nxt in ctx.pairs((r, block), chunk, seed):
            cell = ca * K + cb
            for c, col in enumerate((w, w * gap, w * nxt)):
                runs[r, c] += np.bincount(cell, weights=col, minlength=K * K)

    # bootstrap replicates of the totals
    total = sums.sum(axis=1)
    if n_bb:
        rng = np.random.default_rng([seed, 3])
        weights = np.stack([np.bincount(rng.integers(0, n_bb, n_bb), minlength=n_bb) for _ in range(n_bootstrap)])
        mat = np.ascontiguousarray(sums.transpose(1, 0, 2).reshape(n_bb, F._N_COLS * K * K))
        reps = (weights.astype(np.float64) @ mat).reshape(n_bootstrap, F._N_COLS, K * K)
    else:
        reps = np.zeros((n_bootstrap, F._N_COLS, K * K))
    result = F._assemble(total, reps, runs, K)
    pooled = F._assemble(total.sum(axis=-1, keepdims=True), reps.sum(axis=-1, keepdims=True),
                       runs.sum(axis=-1, keepdims=True), 1)
    baseline = {q: F.Baseline(*(float(getattr(pooled[q], f)[0, 0]) for f in ("value", "control", "excess", "err", "z")))
                for q in F.QUANTITIES}
    direction = {}
    for q in F.DIRECTION_QUANTITIES:
        diff = F._antisym(result[q].value)
        err2 = F._var(F._antisym(result["_reps"][q]))
        if q in ("gap", "next"):
            err2 = err2 + F._var(F._antisym(result["_runs"][q]))
        err = np.sqrt(err2)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(err > 0, diff / err, np.nan)
        direction[q] = F.DirectionDifference(diff, err, z)
    total_w = total[0].sum()
    with_partner = total[5].sum()
    return F.SuccessorMatrix(
        class_names=class_names, class_species=class_species, all_events=all_events,
        count=result["count"], gap=result["gap"], next=result["next"], d_lt2=result["d_lt2"],
        d_lt5=result["d_lt5"], direction=direction, baseline=baseline, n_events=int(n),
        n_single_events=int(single.sum()), n_single_events_per_class=n_single_per_class,
        n_pairs_excluded_big=int(excluded), n_pairs_without_partner=float(total_w - with_partner),
        parameters={"min_singles": min_singles, "all_events": all_events, "big_multiplicity": big_multiplicity,
                    "window": window, "block": block, "n_controls": n_controls, "partner_window": partner_window,
                    "n_bootstrap": n_bootstrap, "bootstrap_block": bblock, "seed": seed},
    )




NAMES = ["A", "B", "C"]
FIELDS = ("value", "control", "excess", "err", "z")


def _assert_same(new, old):
    assert new.class_names == old.class_names and new.class_species == old.class_species
    for q in S.QUANTITIES:
        for f in FIELDS:
            a, b = getattr(getattr(new, q), f), getattr(getattr(old, q), f)
            assert a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True), (q, f)
    for q in S.DIRECTION_QUANTITIES:
        for f in ("diff", "err", "z"):
            assert np.array_equal(getattr(new.direction[q], f), getattr(old.direction[q], f), equal_nan=True), (q, f)
    for q in S.QUANTITIES:
        for f in FIELDS:
            a, b = getattr(new.baseline[q], f), getattr(old.baseline[q], f)
            assert a == b or (np.isnan(a) and np.isnan(b)), (q, f)
    assert (new.n_events, new.n_single_events, new.n_pairs_excluded_big) == (old.n_events, old.n_single_events, old.n_pairs_excluded_big)
    assert new.n_pairs_without_partner == old.n_pairs_without_partner
    assert np.array_equal(new.n_single_events_per_class, old.n_single_events_per_class)
    assert new.parameters == old.parameters


def _call(function, arrays, **kw):
    species, event, raw, x, y = arrays
    kw.setdefault("min_singles", 100)
    kw.setdefault("n_controls", 3)
    return function(species, NAMES, event, raw, x, y, **kw)


@pytest.mark.parametrize("n", [1, 5, 999, 1000, 1001, 4321])
@pytest.mark.parametrize("block", [1, 7, 1000])
def test_block_permutation_is_lexsort_also_with_equal_keys(n, block):
    rng = np.random.default_rng(n * 31 + block)
    for keys in (rng.random(n), np.round(rng.random(n) * 4) / 4, np.zeros(n)):  # with many equal keys
        expected = np.lexsort((keys, np.arange(n) // block))
        got = S._block_permutation(keys, block)
        assert got.dtype == expected.dtype and np.array_equal(got, expected)


@pytest.mark.parametrize("n_threads", [1, 2, 8])
@pytest.mark.parametrize("chunk_slots", [1 << 20, 3000, 1000])
@pytest.mark.parametrize("all_events", [False, True])
def test_successor_matrix_is_bit_identical_to_before(monkeypatch, n_threads, chunk_slots, all_events):
    monkeypatch.setattr(S, "_CHUNK_SLOTS", chunk_slots)
    monkeypatch.setattr(F, "_CHUNK_SLOTS", chunk_slots)  # read by `_old_successor_matrix`
    arrays = _independent(20_000, seed=5, p_multi=0.3)
    old = _call(_old_successor_matrix, arrays, all_events=all_events, n_bootstrap=50)
    new = _call(S.successor_matrix, arrays, all_events=all_events, n_bootstrap=50, n_threads=n_threads)
    _assert_same(new, old)


def test_int16_species_give_the_same_matrix():
    species, event, raw, x, y = _independent(20_000, seed=7, p_multi=0.3)
    species = species.astype(np.int64)
    species[::17] = -1
    species[::29] = -2
    for all_events in (False, True):
        wide = S.successor_matrix(species, NAMES, event, raw, x, y, min_singles=100, n_controls=2, all_events=all_events)
        narrow = S.successor_matrix(species.astype(np.int16), NAMES, event, raw, x, y, min_singles=100, n_controls=2,
                                    all_events=all_events)  # fmt: skip
        _assert_same(narrow, wide)


def _record_runs(monkeypatch):
    runs = []
    control_run = S._Context.control_run

    def recording(self, r, *args, **kwargs):
        runs.append(r)
        return control_run(self, r, *args, **kwargs)

    monkeypatch.setattr(S._Context, "control_run", recording)
    return runs


def test_three_five_three_permutations_computes_only_the_new_ones(monkeypatch):
    arrays = _independent(20_000, seed=9, p_multi=0.2)
    fresh = {n: _call(S.successor_matrix, arrays, n_controls=n) for n in (3, 5)}
    runs = _record_runs(monkeypatch)
    three = _call(S.successor_matrix, arrays, n_controls=3)
    assert runs == [0, 1, 2]
    five = _call(S.successor_matrix, arrays, n_controls=5, parts=three.parts)
    assert runs == [0, 1, 2, 3, 4]
    back = S.successor_matrix_from_parts(five.parts, 3)
    again = _call(S.successor_matrix, arrays, n_controls=3, parts=five.parts)
    assert runs == [0, 1, 2, 3, 4]  # nothing computed for 5 -> 3
    _assert_same(five, fresh[5])
    _assert_same(back, fresh[3])
    _assert_same(again, fresh[3])
    assert len(three.parts.runs) == 3 and len(five.parts.runs) == 5  # the parts of 3 are not changed


def test_parts_of_other_settings_are_refused():
    arrays = _independent(5000, seed=2)
    parts = _call(S.successor_matrix, arrays, n_controls=2).parts
    with pytest.raises(ValueError, match="other settings"):
        _call(S.successor_matrix, arrays, n_controls=3, min_singles=50, parts=parts)


def test_cancel_stops_the_permutations_early(monkeypatch):
    monkeypatch.setattr(S, "_CHUNK_SLOTS", 1000)
    arrays = _independent(40_000, seed=4)
    cancel = threading.Event()
    paired = []
    chunk_pairs = S._Context._chunk_pairs

    def counting(self, seq, k0):
        paired.append(k0)
        if len(paired) == 45:  # the data pass has 40 chunks; cancel in the first permutation
            cancel.set()
        return chunk_pairs(self, seq, k0)

    monkeypatch.setattr(S._Context, "_chunk_pairs", counting)
    with pytest.raises(Cancelled):
        _call(S.successor_matrix, arrays, n_controls=5, cancel=cancel, n_threads=4)
    assert len(paired) < 45 + 2 * 4 + 1  # of 40 + 5 * 40


# --- follow-up of issue #68: the data pass on threads, against the code of commit 2fba5d0 ---


@pytest.mark.parametrize("n_threads", [1, 2, 8])
@pytest.mark.parametrize("chunk_slots, block, bootstrap_block", [(1 << 20, 1000, None), (1000, 7, 300), (3000, 1000, 1300)])
@pytest.mark.parametrize("prepare_block", [1 << 20, 997, 7])
@pytest.mark.parametrize("all_events", [False, True])
def test_successor_matrix_is_bit_identical_to_2fba5d0(monkeypatch, n_threads, chunk_slots, block, bootstrap_block,
                                                       prepare_block, all_events):  # fmt: skip
    """Bootstrap blocks of 300 or 1300 slots straddle the chunks (1001 or 3000 slots): their sums
    get parts from two chunks, added in chunk order. The events are prepared in one block, or in
    blocks of 997 or 7 events (gathered fields, classes, gaps, partner positions per class)."""
    monkeypatch.setattr(S, "_CHUNK_SLOTS", chunk_slots)
    monkeypatch.setattr(S, "_PREPARE_BLOCK", prepare_block)
    monkeypatch.setattr(F, "_CHUNK_SLOTS", chunk_slots)
    arrays = _independent(20_000, seed=11, p_multi=0.3)
    kw = {"all_events": all_events, "n_bootstrap": 50, "block": block, "bootstrap_block": bootstrap_block}
    old = _call(F.successor_matrix, arrays, n_threads=1, **kw)
    new = _call(S.successor_matrix, arrays, n_threads=n_threads, **kw)
    _assert_same(new, old)
    assert np.array_equal(new.parts.total, old.parts.total) and np.array_equal(new.parts.reps, old.parts.reps)


def test_the_data_pass_runs_its_chunks_on_several_threads(monkeypatch):
    monkeypatch.setattr(S, "_CHUNK_SLOTS", 1000)
    arrays = _independent(40_000, seed=4)
    threads = set()
    partner = S._Context.partner

    def recording(self, *args, **kwargs):
        threads.add(threading.get_ident())
        return partner(self, *args, **kwargs)

    monkeypatch.setattr(S._Context, "partner", recording)  # called by the data pass only
    _call(S.successor_matrix, arrays, n_controls=2, n_threads=4)
    assert len(threads) > 1, "the data pass ran on one thread"
    assert threading.get_ident() not in threads


@pytest.mark.parametrize("n_threads", [1, 4])
def test_cancel_stops_the_data_pass_early(monkeypatch, n_threads):
    monkeypatch.setattr(S, "_CHUNK_SLOTS", 1000)
    arrays = _independent(40_000, seed=4)
    cancel = threading.Event()
    partners = []
    partner = S._Context.partner

    def counting(self, *args, **kwargs):
        partners.append(1)
        if len(partners) == 5:
            cancel.set()
        return partner(self, *args, **kwargs)

    monkeypatch.setattr(S._Context, "partner", counting)
    with pytest.raises(Cancelled):
        _call(S.successor_matrix, arrays, n_controls=2, cancel=cancel, n_threads=n_threads)
    assert len(partners) <= 5 + 2 * n_threads  # of 40 chunks


@pytest.mark.parametrize("prepare_block", [1 << 20, 997, 7])
@pytest.mark.parametrize("n_threads", [1, 4])
def test_a_forward_filled_pslep_is_refused_in_any_block(monkeypatch, prepare_block, n_threads):
    """One later ion with a nonzero pslep, in the last block: the same `ValueError` as before."""
    monkeypatch.setattr(S, "_PREPARE_BLOCK", prepare_block)
    species, event, raw, x, y = _independent(20_000, seed=3, p_multi=0.3)
    raw = np.array(raw)
    later = np.flatnonzero(np.r_[False, event[1:] == event[:-1]])
    raw[later[-1]] = 7
    with pytest.raises(ValueError) as old:
        F.successor_matrix(species, NAMES, event, raw, x, y, min_singles=100, n_controls=2, n_threads=1)
    with pytest.raises(ValueError) as new:
        S.successor_matrix(species, NAMES, event, raw, x, y, min_singles=100, n_controls=2, n_threads=n_threads)
    assert str(new.value) == str(old.value)
