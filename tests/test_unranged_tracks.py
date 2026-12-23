"""Decay tracks with a fragment that is not in the range file (issue #94, stage B): the synthetic
checks of the study (not published) -- a channel with an
unranged fragment is found with its parent's m/n, nothing is found without decays, two crossing
tracks are both found, an isotope-rich channel is found as one hit --, the independence of the
thread count."""

import math
import threading

import numpy as np
import pytest
import synthetic_unranged as su

from lime_apt.analysis import unranged_tracks as ut
from lime_apt.analysis.decay_tracks import DecayIon, make_channel
from lime_apt.core.pairs import Cancelled, event_pairs

CO, NB, AL, Y, CS = (("Co", 1),), (("Nb", 1),), (("Al", 1),), (("Y", 1),), (("Cs", 1),)
GE, TE, GE2 = (("Ge", 1),), (("Te", 1),), (("Ge", 2),)
# The study's two synthetic cases. Single-isotope elements: Co+ ranged, Nb+ and CoNb 2+ not (Nb is
# an element of the range file through a small Nb 2+ peak); Y+ ranged, Cs 2+ and CsY 3+ not.
MONO = {
    "F": 4e-3, "mass_range": (20.0, 140.0),
    "peaks": [(AL, 1), (CO, 1), (NB, 1), (NB, 2), (su.CONB, 2), (Y, 1), (CS, 2), (CS, 1), ((("Cs", 1), ("Y", 1)), 3)],
    "weights": [0.2, 0.3, 0.2, 0.04, 0.1, 0.1, 0.03, 0.03, 0.03],
    "ranged": [(AL, 1), (CO, 1), (NB, 2), (Y, 1), (CS, 1)],
}  # fmt: skip
# Isotope-rich: Te+ ranged, Ge2+ and Ge2Te 2+ not, every atom's isotope drawn.
ISO = {
    "F": 3.2e-3, "mass_range": (30.0, 300.0),
    "peaks": [(GE, 1), (GE, 2), (TE, 1), ((("Ge", 1), ("Te", 1)), 1), (GE2, 1), ((("Ge", 2), ("Te", 1)), 2)],
    "weights": [0.3, 0.1, 0.3, 0.1, 0.1, 0.1],
    "ranged": [(GE, 1), (GE, 2), (TE, 1), ((("Ge", 1), ("Te", 1)), 1)],
}  # fmt: skip
CONB = "CoNb 2+ -> Co+ + Nb+"
CSY = "CsY 3+ -> Cs 2+ + Y+"
GE2TE = "Ge2Te 2+ -> Te+ + Ge2+"
N_EVENTS = 200_000
N_NULL = 20
# Parents of up to 4 atoms keep a search of the five elements short (1096 channels instead of the
# 267 112 of the study's 10 atoms); the isotope-rich case has two elements and the study's 10.
MONO_ATOMS = 4


def _search(case, decays, seed, *, isotopes=False, max_atoms=ut.MAX_ATOMS, **kwargs):
    ranges = su.ranges_of(case["ranged"], case["F"], isotopes=isotopes)
    m_n, mult, event = su.dataset(N_EVENTS, case["peaks"], case["weights"], decays, seed, F=case["F"],
                                  bg_range=case["mass_range"], isotopes=isotopes)  # fmt: skip
    i, j = event_pairs(mult, event)
    maps = ut.pair_maps(m_n, event, mult, i, j, ranges, ut.Grid.of(*case["mass_range"], case["F"]), n_null=N_NULL, **kwargs)
    threads = {"n_threads": kwargs["n_threads"]} if "n_threads" in kwargs else {}
    return maps, ut.search_maps(maps, ranges, (), max_atoms=max_atoms, **threads)


def test_every_point_of_a_track_lies_on_its_line():
    """p = mu u + (1 - mu) v for every alpha, whatever the charges: the geometry the vote rests on."""
    from lime_apt.analysis.decay_tracks import apparent_mass_to_charge

    for (m_a, q_a), (m_b, q_b) in (((58.9, 1), (92.9, 1)), ((72.6, 2), (290.5, 1)), ((255.2, 1), (88.9, 2))):
        x, y = apparent_mass_to_charge(m_a, q_a, m_b, q_b, np.linspace(0, 1, 11))
        p, mu = (q_a + q_b) / (m_a + m_b), m_a / (m_a + m_b)
        assert np.allclose(mu / x + (1 - mu) / y, p, rtol=1e-12)


def test_li_ma_significance():
    assert ut.li_ma(np.array([0.0]), np.array([0.0]), 0.1)[0] == 0
    assert ut.li_ma(np.array([10.0]), np.array([100.0]), 0.1)[0] == pytest.approx(0.0, abs=1e-6)  # as expected
    z = ut.li_ma(np.array([20.0, 5.0]), np.array([100.0, 100.0]), 0.1)
    assert z[0] > 0 > z[1]
    # eq. 17 of Li & Ma by hand: 30 on, 100 off, alpha 0.1
    on, off, a = 30.0, 100.0, 0.1
    by_hand = math.sqrt(2 * (on * math.log((1 + a) / a * on / (on + off)) + off * math.log((1 + a) * off / (on + off))))
    assert ut.li_ma(np.array([on]), np.array([off]), a)[0] == pytest.approx(by_hand, rel=1e-12)


def test_gumbel_quantile_of_a_gumbel_sample():
    rng = np.random.default_rng(0)
    sample = rng.gumbel(3.0, 0.5, 20000)
    exact = 3.0 - 0.5 * math.log(-math.log(0.99))
    assert ut.gumbel_quantile(sample, 0.01) == pytest.approx(exact, rel=0.02)


def test_channels_have_a_fragment_that_is_not_in_the_range_file():
    ranges = su.ranges_of(MONO["ranged"], MONO["F"])
    assert ut.molecular_elements(ranges) == ["Al", "Co", "Cs", "Nb", "Y"]  # no molecular ion: all elements
    channels = ut.enumerate_channels(ranges, ("Co", "Nb"), max_atoms=3)
    labels = {c.label for c in channels}
    assert CONB in labels  # Nb+ is not ranged
    assert "Co2 2+ -> Co+ + Co+" not in labels  # degenerate
    ranged = {ut.ion_key(ion) for ion in ut.range_file_decay_ions(ranges)[0]}
    assert all(c.parent.charge in (2, 3) and 2 <= c.parent.n_atoms <= 3 and not c.degenerate for c in channels)
    assert all(ut.ion_key(c.fragment_a) not in ranged or ut.ion_key(c.fragment_b) not in ranged for c in channels)
    # with Ge2+ ranged the channel of the isotope-rich case has both fragments ranged: stage A's
    iso = su.ranges_of([*ISO["ranged"], (GE2, 1)], ISO["F"], isotopes=True)
    assert ut.molecular_elements(iso) == ["Ge", "Te"]
    assert GE2TE not in {c.label for c in ut.enumerate_channels(iso, ("Ge", "Te"), max_atoms=3)}


def test_a_channel_with_an_unranged_fragment_is_found_with_its_parent_mass():
    """CoNb 2+ -> Co+ + Nb+, 200 decays (the study found it from 50 on): one hit whose first formula
    is the channel, the parent's apparent m/n within +-0.5 FWHM of (m_Co + m_Nb) / 2."""
    true_mn = (su.mass("Co") + su.mass("Nb")) / 2
    for seed in (1, 3):
        _, search = _search(MONO, [(*su.BASE_CHANNEL, 200)], seed, max_atoms=MONO_ATOMS)
        assert [h.channel.label for h in search.hits] == [CONB], seed
        (hit,) = search.hits
        assert abs(math.log(hit.parent_mn / true_mn)) <= 0.5 * MONO["F"]
        assert hit.mu == pytest.approx(su.mass("Co") / (su.mass("Co") + su.mass("Nb")), rel=1e-9)
        assert hit.z >= search.threshold >= ut.SIGNAL_Z and hit.pairs >= ut.MIN_PAIRS
        first = hit.formulas[0]
        assert (first.a_ranged, first.b_ranged, first.parent_ranged) == (True, False, False)
        assert hit.number == 1 and first.channel.number == 1
    # the study's numbers for seed 3 (b03_synthetic.json, 200 decays: z 20.06, 113 pairs)
    assert hit.z == pytest.approx(20.06, abs=0.005) and hit.pairs == pytest.approx(113, abs=0.5)


def test_without_decays_nothing_is_found():
    for seed in (201, 202):
        _, search = _search(MONO, [], seed, max_atoms=MONO_ATOMS)
        assert search.hits == (), seed
        assert search.real_max < ut.SIGNAL_Z <= search.threshold
        assert len(search.null_max) == N_NULL


def test_two_crossing_tracks_are_both_found():
    """CoNb 2+ -> Co+ + Nb+ and CsY 3+ -> Y+ + Cs 2+, 400 decays each: both are hits, and nothing
    else is -- the formulas that borrowed their pairs are their alternatives."""
    for seed in (1, 3):
        _, search = _search(MONO, [((CO, 1), (NB, 1), 400), ((Y, 1), (CS, 2), 400)], seed, max_atoms=MONO_ATOMS)
        assert sorted(h.channel.label for h in search.hits) == [CONB, CSY], seed
        assert all(len(h.formulas) >= 1 and h.formulas[0].z_first == pytest.approx(h.z) or h.number > 1 for h in search.hits)
    # the study's numbers for seed 3 (crossing: CsY 31.1 / 233 pairs, CoNb 26.14 / 183 pairs)
    by_label = {h.channel.label: h for h in search.hits}
    assert by_label[CSY].z == pytest.approx(31.10, abs=0.005) and by_label[CSY].pairs == pytest.approx(233, abs=0.5)
    assert by_label[CONB].z == pytest.approx(26.14, abs=0.005) and by_label[CONB].pairs == pytest.approx(183, abs=0.5)


def test_an_isotope_rich_channel_is_one_hit():
    """Ge2Te 2+ -> Ge2+ + Te+ with every atom's isotope drawn, 1600 decays: one hit, not one per
    isotopologue line; without decays none. The study's numbers for seed 1: z 14.63, 82 pairs."""
    _, search = _search(ISO, [((GE2, 1), (TE, 1), 1600)], 1, isotopes=True)
    assert [h.channel.label for h in search.hits] == [GE2TE]
    (hit,) = search.hits
    assert hit.z == pytest.approx(14.63, abs=0.005) and hit.pairs == pytest.approx(82, abs=0.5)
    assert search.threshold == pytest.approx(6.04, abs=0.005)
    assert hit.channel.track_weight.size > 10  # many isotopologue tracks, one hit
    _, nothing = _search(ISO, [], 201, isotopes=True)
    assert nothing.hits == ()


def test_the_search_does_not_depend_on_the_thread_count():
    """One thread against several (3, over small blocks): the maps and every number of the search the
    same, bit for bit. The count is fixed here, not read from the free memory of the machine."""
    decays = [((CO, 1), (NB, 1), 400), ((Y, 1), (CS, 2), 400)]
    maps_one, one = _search(MONO, decays, 2, max_atoms=MONO_ATOMS, n_threads=1, block_size=4096)
    maps_many, many = _search(MONO, decays, 2, max_atoms=MONO_ATOMS, n_threads=3, block_size=4096)
    assert -(-maps_many.n_real // 4096) > 1  # several blocks, or the threads share nothing
    for a, b in zip((maps_one.real, maps_one.control, *maps_one.nulls), (maps_many.real, maps_many.control, *maps_many.nulls), strict=True):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert np.array_equal(maps_one.spectrum, maps_many.spectrum)
    assert (maps_one.n_real, maps_one.n_doubles) == (maps_many.n_real, maps_many.n_doubles)
    assert one == many  # every hit, formula, significance, threshold and null maximum
    assert len(one.hits) == 2
    # and the maps do not depend on the block size
    maps_whole, whole = _search(MONO, decays, 2, max_atoms=MONO_ATOMS, n_threads=1)
    assert np.array_equal(maps_whole.real[0], maps_one.real[0]) and np.array_equal(maps_whole.control[1], maps_one.control[1])
    assert whole == one


def test_fields_are_float32_and_cumulative_over_the_segments():
    grid = ut.Grid.of(20.0, 140.0, 4e-3)
    hough = ut.Hough(grid, n_threads=1)
    rng = np.random.default_rng(1)
    ix = rng.integers(0, grid.n - 40, 300)
    iy = ix + rng.integers(20, 40, 300)
    idx = np.unique(ix * grid.n + iy)
    cnt = rng.integers(1, 5, idx.size).astype(np.int32)
    field = hough.transform(idx, cnt)
    assert field.dtype == np.float32 and field.shape == (hough.n_mu, hough.n_p, hough.n_seg)
    assert np.all(np.diff(field, axis=2) >= 0)  # summed over the segments up to each one
    # every cell votes once per mu (inside the p range and R_MAX): the last segment holds all of them
    assert field[:, :, -1].sum(axis=1).max() == cnt.sum()
    assert np.array_equal(field, np.rint(field))  # whole numbers: exact, whatever the order of the sums
    # linear: the field of a part and of the rest add up to the whole
    half = idx.size // 2
    assert np.array_equal(hough.transform(idx[:half], cnt[:half]) + hough.transform(idx[half:], cnt[half:]), field)


def test_known_tracks_are_masked():
    """With the channel's own track masked (as a known or stage-A track is) it is not a hit."""
    case = MONO
    ranges = su.ranges_of(case["ranged"], case["F"])
    m_n, mult, event = su.dataset(N_EVENTS, case["peaks"], case["weights"], [(*su.BASE_CHANNEL, 400)], 1, F=case["F"], bg_range=case["mass_range"])
    i, j = event_pairs(mult, event)
    known = make_channel(1, DecayIon((("Co", 1), ("Nb", 1)), 2), DecayIon(CO, 1), DecayIon(NB, 1))
    grid = ut.Grid.of(*case["mass_range"], case["F"])
    maps = ut.pair_maps(m_n, event, mult, i, j, ranges, grid, n_null=N_NULL)
    assert [h.channel.label for h in ut.search_maps(maps, ranges, (), max_atoms=MONO_ATOMS).hits] == [CONB]
    masked = ut.search_maps(maps, ranges, (known,), max_atoms=MONO_ATOMS)
    assert masked.hits == () and masked.n_masked_channels == 1
    assert masked.pairs_searched < masked.pairs_off_veto
    # the whole search in one call gives the same as its two steps, with the parent's mass spectrum
    whole = ut.unranged_track_search(m_n, event, mult, i, j, ranges, case["F"], (), case["mass_range"], n_null=N_NULL,
                                     max_atoms=MONO_ATOMS)  # fmt: skip
    assert [h.channel.label for h in whole.hits] == [CONB]
    peak = whole.hits[0].formulas[0].parent_peak
    assert peak is not None and peak.excess > 1000 and not peak.on_range  # CoNb 2+ has a peak, and no range
    # ... and the mirror test of stage A's list (issue #101): the excess is on the exact track
    mirror = whole.hits[0].mirror
    assert mirror is not None and mirror.difference.z > 5 and mirror.exact.value > 5 * abs(mirror.mirror.value)
    assert ut.search_maps(maps, ranges, (), max_atoms=MONO_ATOMS).hits[0].mirror is None  # not counted by the map search


def test_unranged_peaks_are_found_and_masked():
    case = MONO
    ranges = su.ranges_of(case["ranged"], case["F"])
    m_n, mult, event = su.dataset(N_EVENTS, case["peaks"], case["weights"], [], 5, F=case["F"], bg_range=case["mass_range"])
    i, j = event_pairs(mult, event)
    grid = ut.Grid.of(*case["mass_range"], case["F"])
    maps = ut.pair_maps(m_n, event, mult, i, j, ranges, grid, n_null=0)
    peaks, intervals = ut.unranged_peaks(maps.spectrum, grid, ranges)
    centres = np.array([p.centre for p in peaks])
    # Nb+, CoNb 2+, Cs 2+ and CsY 3+ have peaks and no range
    for mass in (su.mass("Nb"), (su.mass("Co") + su.mass("Nb")) / 2, su.mass("Cs") / 2, (su.mass("Cs") + su.mass("Y")) / 3):
        assert np.min(np.abs(np.log(centres / mass))) < case["F"], mass
    assert intervals.shape == (len(peaks), 2)
    # a cell on an unranged peak line is masked only with the intervals
    on_line = grid.cells_of(np.array([math.log(30.0)]), np.array([math.log(su.mass("Nb"))]))[0]
    assert not ut.cell_mask(grid, ranges, on_line)[0]
    assert ut.cell_mask(grid, ranges, on_line, unranged=intervals)[0]
    # the band at the diagonal
    near = grid.cells_of(np.array([math.log(40.0)]), np.array([math.log(40.0) + 2 * case["F"]]))[0]
    assert ut.cell_mask(grid, ranges, near)[0] and not ut.cell_mask(grid, ranges, near, diagonal=0)[0]


def test_the_search_can_be_cancelled():
    cancel = threading.Event()
    cancel.set()
    ranges = su.ranges_of(MONO["ranged"], MONO["F"])
    m_n, mult, event = su.dataset(20_000, MONO["peaks"], MONO["weights"], [], 1, F=MONO["F"], bg_range=MONO["mass_range"])
    i, j = event_pairs(mult, event)
    grid = ut.Grid.of(*MONO["mass_range"], MONO["F"])
    with pytest.raises(Cancelled):
        ut.pair_maps(m_n, event, mult, i, j, ranges, grid, n_null=2, cancel=cancel)
    maps = ut.pair_maps(m_n, event, mult, i, j, ranges, grid, n_null=2)
    with pytest.raises(Cancelled):
        ut.search_maps(maps, ranges, (), max_atoms=3, cancel=cancel)


def test_the_default_mass_range_holds_the_doubles_quantiles_rounded_outward():
    """The default m/n range: from the 0.1 % to the 99.9 % quantile of the m/n of the ions of
    double events (singles and triples left out), rounded outward to 0.1 Da, block by block; the
    upper bound at least 1000 Da (`MIN_UPPER`), the quantile where it lies above."""
    rng = np.random.default_rng(3)
    sizes = rng.choice((1, 2, 3), size=60_000, p=(0.5, 0.3, 0.2))
    mult = np.repeat(sizes, sizes).astype(np.uint32)
    m_n = np.exp(rng.uniform(np.log(2.0), np.log(400.0), size=mult.size)).astype(np.float32)
    m_n[mult != 2] *= 10.0  # singles and triples reach to 4000 Da: they must not count
    lo, hi = ut.doubles_mass_range(m_n, mult, min_upper=0.0)
    q_lo, q_hi = np.quantile(m_n[mult == 2].astype(np.float64), ut.DEFAULT_QUANTILES)
    assert lo <= q_lo and hi >= q_hi  # holds the exact quantiles
    assert q_lo - lo < 0.1 + q_lo * 2e-4 and hi - q_hi < 0.1 + q_hi * 2e-4  # by at most one step (and one bin)
    assert round(lo * 10) == lo * 10 or abs(lo * 10 - round(lo * 10)) < 1e-6
    assert abs(hi * 10 - round(hi * 10)) < 1e-6
    assert ut.doubles_mass_range(m_n, mult, min_upper=0.0, block_size=7777) == (lo, hi)  # not the blocks
    # the rule: the doubles reach to about 400 Da, so the upper bound is 1000 Da, the lower one the quantile's
    assert ut.MIN_UPPER == 1000.0 and hi < 1000.0
    assert ut.doubles_mass_range(m_n, mult) == (lo, 1000.0)
    # doubles reaching to about 4000 Da: the quantile is above 1000 Da and stays
    heavy = m_n * np.float32(10.0)
    h_lo, h_hi = ut.doubles_mass_range(heavy, mult)
    assert h_hi > 1000.0 and (h_lo, h_hi) == ut.doubles_mass_range(heavy, mult, min_upper=0.0)
    assert h_hi >= np.quantile(heavy[mult == 2].astype(np.float64), ut.DEFAULT_QUANTILES[1])
    # the lower bound never below one step; no double event: ValueError
    tiny = np.full(4, 0.01, np.float32)
    assert ut.doubles_mass_range(tiny, np.full(4, 2, np.uint32))[0] == 0.1
    with pytest.raises(ValueError):
        ut.doubles_mass_range(m_n[:3], np.ones(3, np.uint32))


def test_the_default_elements_need_one_percent_of_the_ranged_atoms():
    """A range file with a trace element: Ti (0.5 % of the ions) stays out; atoms are counted with
    their number per ion (Co2 counts twice), ions outside the ranges not at all."""
    co, nb, ti, co2 = (("Co", 1),), (("Nb", 1),), (("Ti", 1),), (("Co", 2),)
    ranges = su.ranges_of([(co, 1), (nb, 1), (ti, 1), (co2, 1)], 4e-3)
    centre = {name: (lo + hi) / 2 for name, lo, hi in zip(
        [ranges.species_names[k] for k in ranges.range_species], ranges.range_lower, ranges.range_upper, strict=True)}
    m_n = np.concatenate([
        np.full(600, centre["Co"]), np.full(300, centre["Nb"]), np.full(5, centre["Ti"]), np.full(95, centre["Co2"]),
        np.full(5000, 7.77),  # outside every range
    ]).astype(np.float32)  # fmt: skip
    shares = ut.ranged_atom_shares(m_n, ranges, block_size=333)
    atoms = 600 + 300 + 5 + 2 * 95
    assert shares == pytest.approx({"Co": 790 / atoms, "Nb": 300 / atoms, "Ti": 5 / atoms})
    assert shares["Ti"] < ut.MIN_ELEMENT_SHARE
    assert ut.default_elements(shares, ("Co", "Nb", "Ti")) == ("Co", "Nb")
    assert ut.default_elements(shares, ("Nb", "Ti")) == ("Nb",)  # only the choices
    assert ut.ranged_atom_shares(np.full(3, 7.77, np.float32), ranges) == {"Co": 0.0, "Nb": 0.0, "Ti": 0.0}
