"""The sector estimate of in-flight dissociation for every multiplicity and the PME without it
(issues #26 part 4, #95): ion classes and pair regions, the counting against the reference, the five
synthetic scenes of the study with their expectations, and the bookkeeping of PME'."""

import threading
import tracemalloc

import numpy as np
import pytest
import synthetic_dissociation as sd

from lime_apt.analysis.dissociation import (
    DOWN_FAR,
    DOWN_NEAR,
    HIGH_FAR,
    INVALID,
    LOW_FAR,
    LOW_NEAR,
    MAX_CLASS_MULTIPLICITY,
    N_ION_CLASSES,
    N_MULTIPLICITY_CLASSES,
    N_PAIR_LABELS,
    PAIR_REGIONS,
    UP_FAR,
    UP_NEAR,
    VETOED,
    IonClassifier,
    OffPeakExcess,
    TrackAcceptance,
    off_peak_excess,
    peak_positions,
    pme_without_dissociation,
    random_track_acceptance,
    solve_decays,
)
from lime_apt.analysis.multiplicity import (
    correct_multiplicity_for_efficiency,
    multiplicity_statistics,
)
from lime_apt.core.pairs import Cancelled
from lime_apt.reference import dissociation as reference
from lime_apt.reference.pairs import pairs_within_events

F = 4e-3
SECTOR_LABEL = UP_FAR * N_ION_CLASSES + DOWN_FAR  # lighter ion up, heavier down, both inside the span


def _mixed_dataset(n_events=30_000, seed=3):
    """Events of 1 to 7 ions with decays among the doubles: every pass of the counting has pairs."""
    return sd.dataset(n_events, decays=800, seed=seed, rel_fwhm=F, multiplicities=(1, 2, 3, 4, 5, 7),
                      probabilities=(0.4, 0.3, 0.15, 0.08, 0.05, 0.02))  # fmt: skip


# --- ion classes and pair regions -----------------------------------------------------------------


def test_ion_classes_by_hand():
    """Peak lines of the synthetic range file: Al+, Co+, CoNb 2+, Nb+. An ion on a range (widened by
    1 F) is vetoed; off it, it is up or down from the nearest peak line, near within 3 F of a
    range, low below the lowest line and high above the highest, invalid without a positive m/n."""
    ranges = sd.ranges(F)
    m = sd.masses()
    al, co, conb, nb = m["Al"], m["Co"], (m["Co"] + m["Nb"]) / 2, m["Nb"]
    classifier = IonClassifier(ranges, F)
    np.testing.assert_allclose(np.exp(classifier.points), [al, co, conb, nb], rtol=1e-5)
    sigma = F * sd.FWHM_TO_SIGMA
    edge = 3 * sigma  # the ranges end 3 sigma from their peaks, the veto 1 F beyond
    values = {
        co: VETOED,
        co * (1 + edge + 0.5 * F): VETOED,
        co * (1 + edge + 2 * F): UP_NEAR,
        co * (1 - edge - 2 * F): DOWN_NEAR,
        co * 1.1: UP_FAR,
        conb * 0.9: DOWN_FAR,  # nearer to CoNb 2+ than to Co+
        al * (1 - edge - 2 * F): LOW_NEAR,
        al * 0.5: LOW_FAR,
        nb * 1.2: HIGH_FAR,
    }
    got = classifier.of_log(np.log(np.array(list(values))))
    assert got.tolist() == list(values.values())
    assert classifier.of_mass(np.array([co, 0.0, -1.0, np.nan], dtype=np.float32)).tolist() == [VETOED, INVALID, INVALID, INVALID]


def test_pair_regions_by_hand():
    """Labels are (class of the lighter ion, class of the heavier ion). The sector: both inside the
    span, neither vetoed, not both near, one up and one down."""
    r = PAIR_REGIONS
    assert r["sector"][UP_FAR, DOWN_FAR] and r["toward"][UP_FAR, DOWN_FAR] and not r["apart"][UP_FAR, DOWN_FAR]
    assert r["sector"][DOWN_FAR, UP_NEAR] and r["apart"][DOWN_FAR, UP_NEAR]
    assert not r["off peaks"][UP_NEAR, DOWN_NEAR]  # both in node zones
    assert not r["off peaks"][VETOED, DOWN_FAR] and not r["off peaks"][UP_FAR, INVALID]
    assert r["both up"][UP_FAR, UP_FAR] and r["both up"][UP_FAR, HIGH_FAR] and r["both down"][LOW_FAR, DOWN_FAR]
    # the span rule: one up, one down, but the lighter ion below the lowest peak line
    assert r["outside span"][LOW_FAR, UP_FAR] and not r["sector"][LOW_FAR, UP_FAR]
    assert r["outside span"][DOWN_FAR, HIGH_FAR]
    # the four directions split the region off the peaks without overlap
    parts = sum(r[name].astype(int) for name in ("sector", "outside span", "both up", "both down"))
    np.testing.assert_array_equal(parts, r["off peaks"].astype(int))
    np.testing.assert_array_equal(r["toward"] | r["apart"], r["sector"])
    assert not (r["toward"] & r["apart"]).any()


# --- the counting ---------------------------------------------------------------------------------


def test_counting_equals_the_reference_for_every_multiplicity():
    ranges = sd.ranges(F)
    m_n, mult, event = _mixed_dataset(8_000)
    excess = off_peak_excess(m_n, event, mult, ranges, F)
    peak_lines = peak_positions(ranges)
    i, j = pairs_within_events(event)
    for select in (mult[i] == 2, mult[i] == 3, mult[i] >= 4):  # the three passes of the fast version
        expected = reference.sector_excess(m_n, event, mult, i[select], j[select], ranges, peak_lines, F, n_groups=excess.n_groups)
        assert expected
        for (region, m), (value, error, per_group) in expected.items():
            k = m - 2
            got = excess.value(region, k)
            assert got.value == pytest.approx(value, abs=1e-9), (region, m)
            assert got.error == pytest.approx(error, rel=1e-9, abs=1e-9), (region, m)
            np.testing.assert_allclose(excess.excess_groups(region)[:, k], per_group, atol=1e-9)
    assert excess.events.tolist()[:6] == [int(np.count_nonzero(mult == m)) // m for m in range(2, 8)]
    assert int(excess.ions_per_group.sum()) == mult.size
    assert int(excess.multi_ions_per_group.sum()) == int(np.count_nonzero(mult > 1))


def test_counting_does_not_depend_on_threads_or_blocks():
    """One thread against the default number and against other block sizes: bit-identical."""
    ranges = sd.ranges(F)
    m_n, mult, event = _mixed_dataset(6_000)
    one = off_peak_excess(m_n, event, mult, ranges, F, n_threads=1)
    assert one.real.sum() > 0 and one.control.sum() > 0
    for kwargs in ({}, {"n_threads": 4, "block_size": 1500}, {"n_threads": 3, "block_size": 999}):
        other = off_peak_excess(m_n, event, mult, ranges, F, **kwargs)
        for name in ("real", "control", "events", "events_with_partner", "ion_classes", "ions_per_group", "multi_ions_per_group"):
            np.testing.assert_array_equal(getattr(other, name), getattr(one, name), err_msg=f"{name} with {kwargs}")
        for k in range(N_MULTIPLICITY_CLASSES):
            assert other.value("sector", k) == one.value("sector", k)


def test_counting_memory_does_not_grow_with_the_number_of_mixes():
    ranges = sd.ranges(F)
    m_n, mult, event = _mixed_dataset(15_000)
    peaks = []
    for mixes in (2, 8):
        tracemalloc.start()
        off_peak_excess(m_n, event, mult, ranges, F, mixes=mixes, n_threads=1, block_size=4000)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert peaks[1] < 1.05 * peaks[0], peaks


def test_counting_can_be_cancelled():
    ranges = sd.ranges(F)
    m_n, mult, event = _mixed_dataset(5_000)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        off_peak_excess(m_n, event, mult, ranges, F, cancel=cancel)


# --- the synthetic scenes of the study (its script 24) ---------------------------------------------


def _scene_channel():
    """Acceptance of the sector and the fragments' classes for the scenes' one channel, from its
    own geometry (200 000 decays of an independent sample, as the study)."""
    classifier = IonClassifier(sd.ranges(sd.SCENE_FWHM), sd.SCENE_FWHM)
    fx, fy = sd.scene_fragments(np.random.default_rng(sd.SCENE_REFERENCE_SEED), 200_000)
    lighter = classifier.of_log(np.log(np.minimum(fx, fy))).astype(np.int64)
    heavier = classifier.of_log(np.log(np.maximum(fx, fy))).astype(np.int64)
    fragments = np.bincount(np.stack([lighter, heavier]).ravel(), minlength=N_ION_CLASSES).astype(np.float64)
    fragments /= fragments.sum()
    a_s = float(PAIR_REGIONS["sector"][lighter, heavier].mean())
    return TrackAcceptance(a_s, 200_000, (20.0, 120.0), tuple(float(f) for f in fragments), float("nan"), *([float("nan")] * 4))


_SCENES: dict = {}


def _scene(scenario, seed=0):
    """One scene counted and estimated as in the study: per multiplicity class the decays for
    decays independent of each other (kappa 1) and for at most one per event (kappa 0), the
    estimate without the take-back, and PME' from the kappa-1 gains; cached per (scenario, seed)."""
    if (scenario, seed) not in _SCENES:
        channel = _scene_channel()
        m_n, mult, event, truth = sd.sector_scene(sd.SCENE_SEED_BASE + seed, scenario)
        excess = off_peak_excess(m_n, event, mult, sd.ranges(sd.SCENE_FWHM), sd.SCENE_FWHM)
        e_g = excess.excess_groups("sector")
        value, error = excess.excess("sector")
        pool = excess.pool()
        fragments = np.asarray(channel.fragments)
        solved = {
            kappa: [solve_decays(value[k], channel.central, k + 2, excess.events_with_partner[k], pool[k], fragments, kappa)
                    for k in range(N_MULTIPLICITY_CLASSES)]
            for kappa in (1.0, 0.0)
        }  # fmt: skip
        gain = np.array([x.gain if x.gain and np.isfinite(x.gain) else channel.central for x in solved[1.0]])
        decays_g = {m: e_g[:, m - 2] / gain[m - 2] for m in range(2, MAX_CLASS_MULTIPLICITY + 1)}
        from lime_apt.analysis.dissociation import _pme_without_decays

        per_group = (excess.ions_per_group.astype(float), excess.multi_ions_per_group.astype(float))
        pme = _pme_without_decays(mult, event, decays_g, excess.n_groups, channel.central, None, 0.0, None, per_group)
        without = _pme_without_decays(mult, event, {m: e_g[:, m - 2] / channel.central for m in decays_g}, excess.n_groups,
                                      channel.central, None, 0.0, None, per_group)  # fmt: skip
        _SCENES[(scenario, seed)] = {
            "truth": truth["decays"][2 : 2 + N_MULTIPLICITY_CLASSES], "excess": value, "excess_err": error,
            "decays": np.array([x.decays for x in solved[1.0]]), "decays_err": error / gain,
            "decays_single": np.array([x.decays for x in solved[0.0]]), "decays_without_4": value / channel.central,
            "both_up": excess.excess("both up")[0], "both_down": excess.excess("both down")[0],
            "pme_true": truth["multi"] / truth["ions"], "pme_observed": float(np.count_nonzero(mult > 1) / mult.size),
            "pme_estimate": pme.pme, "pme_estimate_err": pme.pme_err, "pme_estimate_without_4": without.pme,
            "A_S": channel.central, "app": (mult, event, excess, channel),
        }  # fmt: skip
    return _SCENES[(scenario, seed)]


def test_scene_known_decays_are_found_for_two_to_five_ions():
    """(i) 3000 events with one decay each per observed multiplicity. The scene has exactly one
    decay per event, so the estimate for "at most one decay per event" is the right one: 3000 within
    its error for m = 2 ... 5. Without the take-back 12-20 % are missing. m = 6 is the method's
    limit: the true events have at most 5 ions, so every event of 6 holds a decay, the control
    consists of decayed events only and the excess all but vanishes."""
    s = _scene("i")
    assert s["truth"][:5].tolist() == [3000] * 5
    for k in range(4):
        assert abs(s["decays_single"][k] - 3000) < 3 * s["decays_err"][k], (k + 2, s["decays_single"][k], s["decays_err"][k])
        assert 0.78 * 3000 < s["decays_without_4"][k] < 0.90 * 3000
    assert s["decays"][4] < 1000 and s["excess"][4] < 0.25 * s["excess"][0]
    assert s["A_S"] == pytest.approx(0.9004, abs=5e-5)


def test_scene_without_decays_is_compatible_with_zero():
    """(ii) no decays: every estimate within its error of zero, PME' the observed PME."""
    s = _scene("ii")
    assert s["truth"].sum() == 0
    for k in range(4):
        assert abs(s["decays"][k]) < 3 * s["decays_err"][k], (k + 2, s["decays"][k], s["decays_err"][k])
    assert abs(s["pme_estimate"] - s["pme_true"]) < 3 * s["pme_estimate_err"]
    assert s["pme_observed"] == s["pme_true"]


def test_scene_correlated_delay_is_not_counted():
    """(iii) 3000 pairs per multiplicity late together (both heavier), no decay: the excess is in
    "both up", the sector counts nothing of it (it turns slightly negative: the control takes back
    here too)."""
    s = _scene("iii")
    for k in range(4):
        assert s["both_up"][k] > 300
        assert s["decays"][k] < 2 * s["decays_err"][k]
        assert abs(s["decays"][k]) < 0.06 * 3000
    assert abs(s["pme_estimate"] - s["pme_true"]) < 0.0005


def test_scene_several_decays_at_chance_rate_give_the_pme_to_a_tenth_of_a_percent():
    """(iv-a) every true ion decays with probability 0.04, so events hold several decays at chance
    rate. The observed PME is 1.7 percentage points above the true one; the estimate comes within
    about 0.12 (without the take-back 0.35). The doubles are exact; for m = 3 ... 5 the truth lies
    between the estimates for independent decays and for at most one per event. The app's own
    PME' (doubles and triples with at most one decay, larger events independent) is at least as
    close."""
    s = _scene("iv-a")
    assert s["pme_observed"] - s["pme_true"] > 0.015
    assert abs(s["pme_estimate"] - s["pme_true"]) < 0.0015
    assert 0.0025 < s["pme_estimate_without_4"] - s["pme_true"] < 0.0045
    assert abs(s["decays"][0] - s["truth"][0]) < 3 * s["decays_err"][0]
    for k in (1, 2, 3):
        assert s["decays"][k] - 2 * s["decays_err"][k] < s["truth"][k] < s["decays_single"][k] + 2 * s["decays_err"][k], k + 2
    mult, event, excess, channel = s["app"]
    app = pme_without_dissociation(mult, event, excess, channel, max_multiplicity=None)
    assert abs(app.pme - s["pme_true"]) < 0.0015


def test_scene_decays_always_in_pairs_are_overcounted():
    """(iv-b) two decays always together in events of 4, 5 and 6 ions (6000 decays each): the pairs
    between the fragments of the two decays stand above the control, and the estimate counts
    about twice (factor 1.8-1.9) -- an error upward, as documented. Nothing in doubles and triples."""
    s = _scene("iv-b")
    assert s["truth"][:5].tolist() == [0, 0, 6000, 6000, 6000]
    for k in (2, 3):
        assert 1.6 < s["decays"][k] / 6000 < 2.1, (k + 2, s["decays"][k])
        assert s["both_down"][k] > 0  # the mark of pairs between two decays; negative with single decays
    for k in (0, 1):
        assert abs(s["decays"][k]) < 3 * s["decays_err"][k]
    assert s["pme_estimate"] < s["pme_true"]  # too much taken out


# --- decays from the excess -----------------------------------------------------------------------


def test_solve_decays_equals_the_reference_and_knows_its_limits():
    pool = np.zeros(N_ION_CLASSES)
    pool[[VETOED, UP_FAR, DOWN_FAR, UP_NEAR]] = 0.80, 0.08, 0.07, 0.05
    fragments = np.zeros(N_ION_CLASSES)
    fragments[[VETOED, UP_FAR, DOWN_FAR]] = 0.2, 0.4, 0.4
    either = (PAIR_REGIONS["sector"] | PAIR_REGIONS["sector"].T).astype(float)
    for m, kappa in ((2, 0.0), (5, 1.0), (5, 0.0)):
        got = solve_decays(900.0, 0.6, m, 20_000, pool, fragments, kappa)
        expected = reference.decays_from_excess(900.0, 0.6, m, 20_000, pool, fragments, either, kappa)
        assert got.solved and got.decays == pytest.approx(expected, rel=2e-3)
        assert got.decays * got.gain == pytest.approx(900.0, rel=1e-9)
        assert got.decays > 900 / 0.6  # the control takes part of every decay back
        assert got.phi == pytest.approx(2 * got.decays / (m * 20_000))
        assert got.taken_back == pytest.approx(0.6 - got.gain)
        assert 0 < got.saturation < 1
    # no excess: no decays, divided by the gain of the first decay
    assert solve_decays(0.0, 0.6, 2, 20_000, pool, fragments, 0.0).decays == 0.0
    negative = solve_decays(-50.0, 0.6, 2, 20_000, pool, fragments, 0.0)
    assert negative.solved and negative.decays == pytest.approx(-50.0 / negative.gain)
    # more excess than any number of decays explains
    none = solve_decays(1e6, 0.6, 2, 20_000, pool, fragments, 0.0)
    assert not none.solved and np.isnan(none.decays) and none.saturation > 1
    # a pool without any ion off the peaks: nothing is taken back
    clean = np.zeros(N_ION_CLASSES)
    clean[VETOED] = 1.0
    on_peaks = np.zeros(N_ION_CLASSES)
    on_peaks[VETOED] = 1.0
    assert solve_decays(60.0, 0.6, 2, 20_000, clean, on_peaks, 0.0).decays == pytest.approx(100.0)


# --- PME' -----------------------------------------------------------------------------------------


def _excess_by_hand(sizes, decayed, partners=None):
    """An `OffPeakExcess` for events of `sizes` ions (one event per group) with one sector pair in
    each event listed in `decayed`, no control pair, and every ion on a peak line."""
    sizes = np.asarray(sizes)
    n = sizes.size
    real = np.zeros((n, N_MULTIPLICITY_CLASSES, N_PAIR_LABELS), np.int64)
    for e in decayed:
        real[e, min(sizes[e], MAX_CLASS_MULTIPLICITY + 1) - 2, SECTOR_LABEL] = 1
    events = np.bincount(np.clip(sizes[sizes >= 2], 2, MAX_CLASS_MULTIPLICITY + 1) - 2, minlength=N_MULTIPLICITY_CLASSES)
    ion_classes = np.zeros((MAX_CLASS_MULTIPLICITY + 1, N_ION_CLASSES), np.int64)
    np.add.at(ion_classes[:, VETOED], np.clip(sizes, 1, MAX_CLASS_MULTIPLICITY + 1) - 1, sizes)
    return OffPeakExcess(F, real, np.zeros_like(real), events, events if partners is None else np.asarray(partners), ion_classes,
                         sizes.astype(np.int64), np.where(sizes > 1, sizes, 0).astype(np.int64), mixes=1)  # fmt: skip


def test_pme_without_dissociation_by_hand():
    """Events: 6 singles, 4 doubles, 2 triples, 1 quadruple (6 + 8 + 6 + 4 = 24 ions, 18 in multiple
    events). One decay each in a double, a triple and the quadruple. A decayed double is a single
    event (multi-hit ions -2, ions -1), a decay in a larger event one ion less (-1, -1):
    doubles and triples (18 - 2 - 1) / (24 - 2) = 15/22, all (18 - 2 - 1 - 1) / (24 - 3) = 14/21."""
    sizes = [1, 2, 1, 3, 2, 1, 1, 2, 1, 3, 2, 1, 4]
    event = np.repeat(np.arange(len(sizes)), sizes)
    mult = np.repeat(sizes, sizes)
    excess = _excess_by_hand(sizes, decayed=(1, 3, 12))
    assert excess.value("sector", 0).value == 1 and excess.value("sector", 2).value == 1
    plain = {"take_back": False}
    result = pme_without_dissociation(mult, event, excess, None, **plain)
    assert result.pme == pytest.approx(15 / 22, abs=1e-15)
    assert result.removed == {2: 1.0, 3: 1.0}
    assert result.acceptance == 1.0
    assert [c.label for c in result.classes] == ["2", "3"] and all(c.counted for c in result.classes)
    every = pme_without_dissociation(mult, event, excess, None, max_multiplicity=None, **plain)
    assert every.pme == pytest.approx(14 / 21, abs=1e-15)
    assert every.removed == {2: 1.0, 3: 1.0, 4: 1.0}
    # an acceptance of one half doubles the decays; nothing is taken back from ions on peak lines
    half = TrackAcceptance(0.5, 1, (1.0, 2.0), tuple(np.eye(N_ION_CLASSES)[VETOED]), 1.0, 0.5, 0.0, 0.0, 0.0)
    for take_back in (False, True):
        halved = pme_without_dissociation(mult, event, excess, half, take_back=take_back)
        assert halved.pme == pytest.approx((18 - 4 - 2) / (24 - 4), abs=1e-12)
        assert halved.classes[0].gain == pytest.approx(0.5)
    with pytest.raises(ValueError, match="take-back"):
        pme_without_dissociation(mult, event, excess, None)
    # without decays: the PME itself and its error over events (#31)
    zero = _excess_by_hand(sizes, decayed=())
    stats = multiplicity_statistics(mult, event)
    none = pme_without_dissociation(mult, event, zero, None, efficiency=0.8, **plain)
    assert none.pme == pytest.approx(stats.pme, abs=1e-15)
    assert none.pme_err == pytest.approx(stats.pme_err, rel=1e-9)
    corrected = correct_multiplicity_for_efficiency(stats, 0.8)
    assert none.corrected == pytest.approx(corrected.pme, abs=1e-15)
    assert none.corrected_err_statistical == pytest.approx(corrected.pme_err_statistical, rel=1e-9)
    # with decays, every decayed event is moved down by one multiplicity before the efficiency correction
    import dataclasses

    for max_multiplicity, counts in ((3, [7.0, 4.0, 1.0, 1.0]), (None, [7.0, 4.0, 2.0, 0.0])):
        moved = pme_without_dissociation(mult, event, excess, None, max_multiplicity=max_multiplicity, efficiency=0.8, **plain)
        expected = correct_multiplicity_for_efficiency(dataclasses.replace(stats, event_counts=np.array(counts)), 0.8)
        assert moved.corrected == pytest.approx(expected.pme, abs=1e-15)
        assert moved.corrected_err_statistical > 0


def test_a_class_is_left_out_and_listed_without_enough_partners_or_without_a_solution():
    sizes = [1, 2, 1, 3, 2, 1, 1, 2, 1, 3, 2, 1, 4, 4, 4]
    event = np.repeat(np.arange(len(sizes)), sizes)
    mult = np.repeat(sizes, sizes)
    partners = np.zeros(N_MULTIPLICITY_CLASSES, np.int64)
    partners[:3] = 4, 2, 1  # only one of the three quadruples has a partner in the control
    excess = _excess_by_hand(sizes, decayed=(1, 3, 12), partners=partners)
    every = pme_without_dissociation(mult, event, excess, None, max_multiplicity=None, take_back=False)
    assert [(c.label, c.counted) for c in every.classes] == [("2", True), ("3", True), ("4", False)]
    assert every.excluded[0].reason == "only 1 of its 3 events have a partner in the control"
    assert every.removed == {2: 1.0, 3: 1.0}
    assert every.pme == pme_without_dissociation(mult, event, excess, None, take_back=False).pme
    # with at least half the events partnered the class counts, scaled up to all its events
    partners[2] = 2
    scaled = pme_without_dissociation(mult, event, _excess_by_hand(sizes, (1, 3, 12), partners), None, max_multiplicity=None, take_back=False)
    assert scaled.removed[4] == pytest.approx(1.5) and scaled.excluded == ()
    # no solution: more excess than any number of decays in the class explains
    full = _excess_by_hand(sizes, decayed=(1, 3, 12))
    full.real[1, 0, SECTOR_LABEL] = 1000
    acceptance = TrackAcceptance(0.5, 1, (1.0, 2.0), tuple(np.eye(N_ION_CLASSES)[UP_FAR]), 1.0, 0.5, 0.0, 0.0, 0.0)
    unsolved = pme_without_dissociation(mult, event, full, acceptance)
    assert [(c.label, c.counted) for c in unsolved.classes] == [("2", False), ("3", True)]
    assert unsolved.excluded[0].reason.startswith("no solution")
    assert 2 not in unsolved.removed


def test_decays_of_the_class_above_twelve_are_split_by_event_counts():
    sizes = [1, 2, 13, 13, 14, 2, 1]
    event = np.repeat(np.arange(len(sizes)), sizes)
    mult = np.repeat(sizes, sizes)
    excess = _excess_by_hand(sizes, decayed=(2, 3, 4))
    assert excess.events[-1] == 3
    result = pme_without_dissociation(mult, event, excess, None, max_multiplicity=None, take_back=False)
    assert result.removed == pytest.approx({2: 0.0, 13: 2.0, 14: 1.0})
    total, multi = sum(sizes), sum(s for s in sizes if s > 1)
    assert result.pme == pytest.approx((multi - 3) / (total - 3), abs=1e-15)
    assert result.classes[-1].label == ">12" and result.classes[-1].decays == pytest.approx(3.0)


def test_random_track_acceptance_starts_at_peak_crossings_and_is_reproducible():
    ranges = sd.ranges(F)
    a = random_track_acceptance(ranges, F, (20.0, 150.0))
    assert a == random_track_acceptance(ranges, F, (20.0, 150.0))
    assert 0 < a.central < a.off_peak < 1
    assert a.central == pytest.approx(a.toward + a.apart)
    assert sum(a.fragments) == pytest.approx(1.0) and len(a.fragments) == N_ION_CLASSES
    # four peak lines, so a quarter of the draws pick the same line twice and are skipped
    assert 2000 < a.n_tracks < 2500
    assert not hasattr(a, "conservative")
    with pytest.raises(ValueError, match="peak line"):
        random_track_acceptance(ranges, F, (30.0, 40.0))
