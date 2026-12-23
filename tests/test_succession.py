"""Tests for the successor matrix (`lime_apt.analysis.succession`, issue #50).

Synthetic per-ion arrays built here directly (event, raw pslep, detector position, species), so
every quantity's expectation is known: with independent events every cell is null; a planted
"A followed quickly and nearby by B" must show in that cell only, with the right sign and size.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from lime_apt.analysis.detector import successive_single_pairs
from lime_apt.analysis.succession import successor_matrix
from lime_apt.core.pairs import Cancelled

QUANTITIES = ("count", "gap", "next", "d_lt2", "d_lt5")


def _arrays(mult, species_per_ion, pslep_per_event, x, y):
    """Per-ion event, raw pslep (first ion only), det_x, det_y from per-event inputs."""
    mult = np.asarray(mult)
    event = np.repeat(np.arange(mult.size), mult)
    starts = np.r_[0, np.cumsum(mult)[:-1]]
    raw = np.zeros(event.size, dtype=np.uint32)
    raw[starts] = pslep_per_event
    return np.asarray(species_per_ion), event, raw, np.asarray(x, np.float32), np.asarray(y, np.float32)


def _independent(n_events, seed, n_species=3, p_multi=0.0):
    """Independent events: species, positions and gaps all random, no order structure."""
    rng = np.random.default_rng(seed)
    mult = np.where(rng.random(n_events) < p_multi, rng.integers(2, 4, n_events), 1)
    n_ions = int(mult.sum())
    species = rng.integers(0, n_species, n_ions)
    pslep = rng.geometric(0.02, n_events)
    r = 30 * np.sqrt(rng.random(n_ions))
    phi = 2 * np.pi * rng.random(n_ions)
    return _arrays(mult, species, pslep, r * np.cos(phi), r * np.sin(phi))


def _run(arrays, names, **kw):
    species, event, raw, x, y = arrays
    kw.setdefault("min_singles", 100)
    return successor_matrix(species, names, event, raw, x, y, **kw)


# --- null test: independent events ---------------------------------------------------------


def test_null_random_labels_give_standard_normal_z():
    """Independent events (random species, positions and gaps): the excess over the controls has
    z ~ N(0, 1) in every cell and quantity, and so has the direction difference. Five datasets,
    3 classes: 9 cells x 5 quantities x 5 = 225 cell z values, 3 x 4 x 5 = 60 direction z values."""
    names = ["A", "B", "C"]
    zs, dz = [], []
    for seed in range(5):
        res = _run(_independent(60_000, seed), names, seed=seed, n_bootstrap=200)
        for q in QUANTITIES:
            z = getattr(res, q).z
            zs += list(z[np.isfinite(z)])
        for q in ("gap", "next", "d_lt2", "d_lt5"):
            z = res.direction[q].z
            dz += list(z[np.triu_indices(len(res.class_names), 1)][: 3])
    zs, dz = np.array(zs), np.array(dz)
    assert zs.size >= 200
    assert abs(zs.mean()) < 0.25, zs.mean()
    assert 0.7 < zs.std() < 1.3, zs.std()
    assert abs(dz.mean()) < 0.4, dz.mean()
    assert 0.6 < dz.std() < 1.4, dz.std()


def test_null_baseline_is_zero_without_structure():
    res = _run(_independent(60_000, 11), ["A", "B", "C"], seed=1)
    for q in ("gap", "next", "d_lt2", "d_lt5"):
        b = res.baseline[q]
        assert abs(b.z) < 4, (q, b)


# --- planted effect ------------------------------------------------------------------------


def _planted(n_events, seed, share=0.3):
    """Single events of species A, B, C (0, 1, 2), random positions and gaps; after an A, with
    probability `share`, the next event is a B within 0.5 mm of the A, one to three pulses later.
    Returns the arrays and the mask of the planted successors."""
    rng = np.random.default_rng(seed)
    species = rng.integers(0, 3, n_events)
    pslep = rng.geometric(0.02, n_events)
    r = 30 * np.sqrt(rng.random(n_events))
    phi = 2 * np.pi * rng.random(n_events)
    x, y = r * np.cos(phi), r * np.sin(phi)
    planted = np.zeros(n_events, bool)
    after_a = np.flatnonzero((species[:-1] == 0) & (rng.random(n_events - 1) < share)) + 1
    after_a = after_a[~np.isin(after_a - 1, after_a)]  # the A itself is not planted
    species[after_a] = 1
    ang = 2 * np.pi * rng.random(after_a.size)
    rad = 0.5 * rng.random(after_a.size)
    x[after_a] = x[after_a - 1] + rad * np.cos(ang)
    y[after_a] = y[after_a - 1] + rad * np.sin(ang)
    pslep[after_a] = rng.integers(1, 4, after_a.size)
    planted[after_a] = True
    return _arrays(np.ones(n_events, int), species, pslep, x, y), planted


def test_planted_a_then_b_found_in_its_cell_only():
    arrays, planted = _planted(80_000, 3)
    res = _run(arrays, ["A", "B", "C"], seed=2)
    names = res.class_names
    a, b = names.index("A"), names.index("B")
    # the planted cell: much closer, much faster, sign and size as built in
    species = arrays[0]
    is_ab = (species[:-1] == 0) & (species[1:] == 1)
    share_planted = planted[1:][is_ab].mean()
    p_random = res.d_lt2.control[a, b]
    expected_excess = share_planted * (1 - p_random)
    assert res.d_lt2.excess[a, b] == pytest.approx(expected_excess, rel=0.1)
    assert res.d_lt2.z[a, b] > 20
    assert res.gap.z[a, b] < -10
    assert res.next.z[a, b] > 10
    assert res.direction["d_lt2"].diff[a, b] == pytest.approx(expected_excess, rel=0.15)
    assert res.direction["d_lt2"].z[a, b] > 20
    assert res.direction["gap"].z[a, b] < -10
    # the reverse order and every other cell stay unremarkable. On the detector against the
    # partner control directly; in gap and P(next) against the other unplanted cells, not
    # against zero: the order control spreads the planted short gaps over all cells, so every
    # unplanted cell has a longer gap than its control (the effect the baseline reports).
    others = [(i, j) for i in range(3) for j in range(3) if (i, j) != (a, b)]
    for i, j in others:
        for q in ("d_lt2", "d_lt5"):
            assert abs(getattr(res, q).z[i, j]) < 4, (names[i], names[j], q)
    for q in ("gap", "next"):
        exc = np.array([getattr(res, q).excess[c] for c in others])
        err = np.array([getattr(res, q).err[c] for c in others])
        assert np.all(np.abs(exc - exc.mean()) < 4 * err), (q, exc, err)
    c = names.index("C")
    for i, j in [(a, c), (b, c)]:  # direction differences of the unplanted pairs
        for q in ("gap", "next", "d_lt2", "d_lt5"):
            assert abs(res.direction[q].z[i, j]) < 4, (names[i], names[j], q)


# --- bookkeeping -----------------------------------------------------------------------------


def test_bookkeeping_in_equals_out_single_events():
    res = _run(_independent(20_000, 5), ["A", "B", "C"], seed=0)
    n = res.count.value
    assert np.all(np.abs(n.sum(axis=1) - n.sum(axis=0)) <= 1)
    assert n.sum() == 20_000 - 1


def test_bookkeeping_in_equals_out_all_events_weighted():
    """All-events version: each pair of events weighs 1, split over its ion pairs; per class,
    out = in up to the two ends of the sequence (each end contributes at most 1)."""
    res = _run(_independent(20_000, 6, p_multi=0.3), ["A", "B", "C"], seed=0, all_events=True)
    n = res.count.value
    assert np.all(np.abs(n.sum(axis=1) - n.sum(axis=0)) <= 1 + 1e-9)
    assert n.sum() == pytest.approx(20_000 - 1)


def test_single_pairs_agree_with_successive_single_pairs():
    arrays = _independent(20_000, 7, p_multi=0.3)
    _, event, raw, _, _ = arrays
    a, _ = successive_single_pairs(event, raw, max_pulse_gap=np.iinfo(np.int64).max)
    res = _run(arrays, ["A", "B", "C"], seed=0)
    assert res.count.value.sum() == a.size


def test_big_multiplicity_events_are_kept_out():
    """All-events version: pairs involving an event with m >= big_multiplicity are counted as
    excluded and enter no cell."""
    rng = np.random.default_rng(0)
    mult = np.where(rng.random(5000) < 0.05, 9, 1)
    n_ions = int(mult.sum())
    arrays = _arrays(mult, rng.integers(0, 2, n_ions), rng.geometric(0.05, mult.size),
                     rng.normal(0, 10, n_ions), rng.normal(0, 10, n_ions))
    res = _run(arrays, ["A", "B"], seed=0, all_events=True)
    big = mult >= 8
    n_excluded = int((big[:-1] | big[1:]).sum())
    assert res.n_pairs_excluded_big == n_excluded
    assert res.count.value.sum() == pytest.approx(mult.size - 1 - n_excluded)


def test_big_multiplicity_pairs_are_counted_in_the_single_event_version_too():
    """The view says how many pairs involve an event of m >= 8; that is the same number in both
    versions (in the single-event version those pairs are no single-event pairs anyway)."""
    rng = np.random.default_rng(1)
    mult = np.where(rng.random(3000) < 0.05, 9, 1)
    n_ions = int(mult.sum())
    arrays = _arrays(mult, rng.integers(0, 2, n_ions), rng.geometric(0.05, mult.size),
                     rng.normal(0, 10, n_ions), rng.normal(0, 10, n_ions))
    big = mult >= 8
    n_excluded = int((big[:-1] | big[1:]).sum())
    assert n_excluded > 0
    for all_events in (False, True):
        res = _run(arrays, ["A", "B"], seed=0, all_events=all_events)
        assert res.n_pairs_excluded_big == n_excluded
        assert res.n_events == mult.size


# --- reproducibility, raw pslep, cancel --------------------------------------------------------


def test_fixed_seed_gives_bit_identical_results():
    arrays = _independent(20_000, 8, p_multi=0.2)
    r1 = _run(arrays, ["A", "B", "C"], seed=4, all_events=True)
    r2 = _run(arrays, ["A", "B", "C"], seed=4, all_events=True)
    r3 = _run(arrays, ["A", "B", "C"], seed=5, all_events=True)
    for q in QUANTITIES:
        for f in ("value", "control", "excess", "err", "z"):
            assert np.array_equal(getattr(getattr(r1, q), f), getattr(getattr(r2, q), f), equal_nan=True)
    assert not np.array_equal(r1.gap.err, r3.gap.err, equal_nan=True)


def test_forward_filled_pslep_is_refused():
    species, event, raw, x, y = _independent(1000, 9, p_multi=0.3)
    starts = np.flatnonzero(np.r_[True, event[1:] != event[:-1]])
    filled = np.repeat(raw[starts], np.diff(np.r_[starts, event.size]))
    with pytest.raises(ValueError, match="raw"):
        successor_matrix(species, ["A", "B", "C"], event, filled, x, y)


@pytest.mark.parametrize("n_controls", [0, 1, -3])
def test_fewer_than_two_controls_is_refused(n_controls):
    """One permutation gives no spread of the control, which enters the error: the error would be
    too small (in the study of issue #37 on measured data, by about a quarter against three or more
    permutations). Refused, with the
    reason in the message, instead of returning errors that look fine."""
    with pytest.raises(ValueError, match=r"n_controls must be at least 2.*spread of the control"):
        _run(_independent(2000, 1), ["A", "B", "C"], n_controls=n_controls)


def test_two_controls_are_enough():
    res = _run(_independent(5000, 2), ["A", "B", "C"], n_controls=2)
    assert np.all(np.isfinite(res.gap.err[res.count.value > 100]))


def test_cancel_stops_the_computation():
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        _run(_independent(5000, 10), ["A", "B", "C"], cancel=cancel)


# --- edge cases ------------------------------------------------------------------------------


def test_no_single_events():
    rng = np.random.default_rng(0)
    mult = np.full(500, 2)
    arrays = _arrays(mult, rng.integers(0, 2, 1000), rng.geometric(0.05, 500),
                     rng.normal(0, 10, 1000), rng.normal(0, 10, 1000))
    res = _run(arrays, ["A", "B"])
    assert res.count.value.sum() == 0
    assert np.all(np.isnan(res.gap.value))
    res = _run(arrays, ["A", "B"], all_events=True)  # the all-events version still has pairs
    assert res.count.value.sum() == pytest.approx(499)


def test_one_class():
    species, event, raw, x, y = _independent(5000, 12, n_species=1)
    res = successor_matrix(np.full(species.size, -1), [], event, raw, x, y)
    assert res.class_names == ["unranged"]
    assert res.count.value.shape == (1, 1)
    assert res.count.value[0, 0] == 4999
    assert res.direction["gap"].diff[0, 0] == 0


@pytest.mark.parametrize("n_events", [1, 2, 3, 50])
def test_very_short_measurement(n_events):
    res = _run(_independent(n_events, 13), ["A", "B", "C"], min_singles=1, block=1000, window=500)
    assert res.count.value.sum() == max(n_events - 1, 0)


def test_rare_species_go_to_other():
    species, event, raw, x, y = _independent(10_000, 14)
    species = species.copy()
    species[:30] = 3  # a fourth species, too rare for a class of its own
    res = successor_matrix(species, ["A", "B", "C", "D"], event, raw, x, y, min_singles=100)
    # classes by frequency, then "other"; no unranged ion, so no class for it
    assert sorted(res.class_names[:3]) == ["A", "B", "C"]
    assert res.class_names[3:] == ["other"]
    assert res.class_species[3] == [3]


# --- unranged (-1) and ambiguous (-2) ions are separate classes (issue #85) --------------------


def _with_unranged_and_ambiguous(n_events=6000, seed=21, p_multi=0.0):
    species, event, raw, x, y = _independent(n_events, seed, n_species=2, p_multi=p_multi)
    rng = np.random.default_rng(seed + 1)
    species = species.copy()
    species[rng.random(species.size) < 0.15] = -1
    species[rng.random(species.size) < 0.15] = -2
    return species, event, raw, x, y


def _reference_counts(species, event, class_of, n_classes, weighted):
    """NumPy reference of the cell counts: every ion of event e with every ion of event e + 1
    (`weighted`: each pair 1 / (m_e * m_e+1); otherwise single events only)."""
    starts = np.flatnonzero(np.r_[True, event[1:] != event[:-1]])
    sizes = np.diff(np.r_[starts, event.size])
    cells = np.zeros((n_classes, n_classes))
    for k in range(starts.size - 1):
        if not weighted and (sizes[k] != 1 or sizes[k + 1] != 1):
            continue
        for a in species[starts[k] : starts[k] + sizes[k]]:
            for b in species[starts[k + 1] : starts[k + 1] + sizes[k + 1]]:
                cells[class_of(a), class_of(b)] += 1.0 / (sizes[k] * sizes[k + 1]) if weighted else 1.0
    return cells


@pytest.mark.parametrize("all_events", [False, True])
def test_unranged_and_ambiguous_ions_are_two_classes(all_events):
    species, event, raw, x, y = _with_unranged_and_ambiguous(p_multi=0.2 if all_events else 0.0)
    res = successor_matrix(species, ["A", "B"], event, raw, x, y, min_singles=100, all_events=all_events, n_controls=2, n_bootstrap=5)
    assert res.class_names[-2:] == ["unranged", "ambiguous"]
    assert res.class_species[-2:] == [[], []]
    classes = {name: k for k, name in enumerate(res.class_names)}

    def class_of(s):
        return classes["unranged" if s == -1 else "ambiguous" if s == -2 else ["A", "B"][s]]

    reference = _reference_counts(species, event, class_of, len(classes), weighted=all_events)
    assert np.allclose(res.count.value, reference)
    assert reference[classes["unranged"]].sum() > 0 and reference[classes["ambiguous"]].sum() > 0


def test_without_ambiguous_ions_there_is_no_ambiguous_class():
    species, event, raw, x, y = _with_unranged_and_ambiguous()
    species = np.where(species == -2, -1, species)
    res = successor_matrix(species, ["A", "B"], event, raw, x, y, min_singles=100, n_controls=2, n_bootstrap=5)
    assert res.class_names[-1] == "unranged" and "ambiguous" not in res.class_names


