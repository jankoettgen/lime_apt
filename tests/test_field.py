"""Field from charge state ratios, equation 14 of Tegg et al. 2024 (issue #47)."""

import threading
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import gammaincinv

import lime_apt.analysis.field as field_module
from lime_apt.analysis.charge_states import ChargeStatePair, charge_state_pairs
from lime_apt.analysis.event_ratio import ratio_over_events
from lime_apt.analysis.field import (
    CONFIDENCE,
    CSR_MAX,
    CSR_MIN,
    MIN_COUNTS,
    MIN_NUMERATOR,
    SidebandBackground,
    charge_state_ratio,
    field_error_from_csr,
    field_from_csr,
    field_map,
    field_per_ion,
    sideband_conflicts,
)
from lime_apt.core.pairs import Cancelled
from lime_apt.io.field_coefficients import csr_coefficients_for
from lime_apt.io.rrng import RrngData


def _al():
    c = csr_coefficients_for("Al", 1)
    return c.a, c.b


def test_al_at_the_papers_mean_csr_gives_their_field():
    """Their Al dataset (Fig. 5): CSR 5.64e-2 corresponds to 22.7 V/nm."""
    assert field_from_csr(5.64e-2, *_al()) == pytest.approx(22.65, abs=0.005)


@pytest.mark.parametrize("csr", [0.0, np.inf, -1.0, np.nan, 0.99e-4, 1.01e4])
def test_outside_the_valid_range_the_field_is_nan_never_a_number(csr):
    """Equation 14 at CSR = 0 would give 16.1 V/nm for Al; the field must be NaN there."""
    assert np.isnan(field_from_csr(csr, *_al()))
    assert np.isnan(field_error_from_csr(csr, 0.01, *_al()))


def test_the_ends_of_the_valid_range_are_inside_and_arrays_keep_their_shape():
    a, b = _al()
    values = field_from_csr(np.array([[CSR_MIN, CSR_MAX], [0.0, 1.0]]), a, b)
    assert values.shape == (2, 2)
    assert np.isfinite(values[0]).all() and np.isnan(values[1, 0]) and np.isfinite(values[1, 1])
    assert values[0, 0] < values[1, 1] < values[0, 1]  # the field grows with the ratio


def test_the_field_error_is_the_derivative_times_the_csr_error():
    a, b = _al()
    csr, err = 5.64e-2, 1e-3
    h = 1e-7
    numeric = (field_from_csr(csr + h, a, b) - field_from_csr(csr - h, a, b)) / (2 * h)
    assert field_error_from_csr(csr, err, a, b) == pytest.approx(abs(numeric) * err, rel=1e-6)
    assert field_error_from_csr(csr, 0.0, a, b) == 0.0


# --- counting: charge state ratio with both errors, per bin and per ion --------------------------

AL_LOW, AL_HIGH, ELSEWHERE = 27.0, 13.5, 40.0


def _al_ranges():
    return RrngData(
        species_names=["Al"],
        species_colors=[None],
        species_composition=[(("Al", 1),)],
        n_atoms=np.array([1], dtype=np.int64),
        range_lower=np.array([13.4, 26.9]),
        range_upper=np.array([13.6, 27.1]),
        range_species=np.array([0, 0], dtype=np.int64),
        overlaps=[],
    )


def _al_pair():
    (pair,) = charge_state_pairs(_al_ranges())
    return pair


def _events(*groups):
    """Per-ion m_n and event from (count, ions of one event) groups, events in order."""
    m_n, event = [], []
    e = 0
    for count, ions in groups:
        for _ in range(count):
            m_n += list(ions)
            event += [e] * len(ions)
            e += 1
    return np.array(m_n, dtype=np.float32), np.array(event, dtype=np.int64)


def test_csr_and_both_errors_by_hand():
    """300 events Al+, 30 Al2+, 10 with one of each, 5 elsewhere: C(2+) = 40, C(+) = 310."""
    m_n, event = _events((300, [AL_LOW]), (30, [AL_HIGH]), (10, [AL_LOW, AL_HIGH]), (5, [ELSEWHERE]))
    r = charge_state_ratio(m_n, event, _al_ranges(), _al_pair())
    p = 40 / 310
    assert (r.high[0], r.low[0], r.n_events[0]) == (40, 310, 340)
    assert r.csr[0] == pytest.approx(p)
    assert r.csr_err_poisson[0] == pytest.approx(p * np.sqrt(1 / 40 + 1 / 310))
    # ratio estimator over events: (Z, N) = (0, 1) x300, (1, 0) x30, (1, 1) x10
    residuals = 300 * p**2 + 30 * 1.0 + 10 * (1 - p) ** 2
    assert r.csr_err[0] == pytest.approx(np.sqrt(340 / 339 * residuals / 310**2))
    a, b = _al()
    assert r.field[0] == pytest.approx(field_from_csr(p, a, b))
    assert r.field_err[0] == pytest.approx(field_error_from_csr(p, r.csr_err[0], a, b))
    assert r.field_err_poisson[0] == pytest.approx(field_error_from_csr(p, r.csr_err_poisson[0], a, b))
    assert r.log10_csr[0] == pytest.approx(np.log10(p))
    assert r.log10_csr_err[0] == pytest.approx(r.csr_err[0] / (p * np.log(10)))
    assert (r.a, r.b, r.element, r.n_low, r.isotopes) == (a, b, "Al", 1, (27,))


def test_events_holding_both_charge_states_make_the_event_error_differ_from_poisson():
    """Same counts, once in single events, once with every Al2+ in an event with an Al+: the
    Poisson error cannot tell them apart, the error over events can."""
    single_m, single_e = _events((200, [AL_LOW]), (40, [AL_HIGH]))
    paired_m, paired_e = _events((160, [AL_LOW]), (40, [AL_LOW, AL_HIGH]))
    single = charge_state_ratio(single_m, single_e, _al_ranges(), _al_pair())
    paired = charge_state_ratio(paired_m, paired_e, _al_ranges(), _al_pair())
    assert single.csr[0] == paired.csr[0] == 0.2
    assert single.csr_err_poisson[0] == paired.csr_err_poisson[0]
    assert paired.csr_err[0] < single.csr_err[0]


def _all_nan(r, k=0):
    derived = (r.csr, r.csr_err, r.csr_err_poisson, r.log10_csr, r.log10_csr_err, r.field, r.field_err)
    return all(np.isnan(values[k]) for values in derived)


def test_min_counts_applies_to_the_sum_of_both_peaks():
    m_n, event = _events((300, [AL_LOW]), (40, [AL_HIGH]))
    r = charge_state_ratio(m_n, event, _al_ranges(), _al_pair(), min_counts=341)
    assert not r.valid[0] and not r.bound[0] and (r.high[0], r.low[0]) == (40, 300)
    assert _all_nan(r) and np.isnan(r.csr_upper[0]) and np.isnan(r.field_upper[0])
    at = charge_state_ratio(m_n, event, _al_ranges(), _al_pair(), min_counts=340)
    assert at.valid[0] and not at.bound[0] and np.isnan(at.csr_upper[0])
    assert at.csr[0] == pytest.approx(40 / 300)


def test_no_higher_charge_state_gives_an_upper_bound_not_a_value():
    """Numerator 0: the exact one-sided 95 % Poisson limit, 3.00 counts, over the 300 below."""
    m_n, event = _events((300, [AL_LOW]))
    r = charge_state_ratio(m_n, event, _al_ranges(), _al_pair())
    assert r.bound[0] and not r.valid[0] and _all_nan(r)
    assert r.csr_upper[0] == pytest.approx(-np.log(0.05) / 300)
    assert r.log10_csr_upper[0] == pytest.approx(np.log10(r.csr_upper[0]))
    assert r.field_upper[0] == pytest.approx(field_from_csr(r.csr_upper[0], *_al()))
    assert (r.min_numerator, r.confidence) == (MIN_NUMERATOR, CONFIDENCE) == (1, 0.95)


def test_a_numerator_below_min_numerator_gives_the_poisson_limit_of_its_count():
    """2 counts: the bound mu solves P(N <= 2 | mu) = 1 - confidence (6.30 counts at 0.95),
    checked against the Poisson sum directly at two confidence levels."""
    m_n, event = _events((300, [AL_LOW]), (2, [AL_HIGH]))
    for confidence in (0.95, 0.8):
        r = charge_state_ratio(m_n, event, _al_ranges(), _al_pair(), min_numerator=3, confidence=confidence)
        assert r.bound[0] and not r.valid[0]
        mu = r.csr_upper[0] * 300
        assert np.exp(-mu) * (1 + mu + mu**2 / 2) == pytest.approx(1 - confidence)
    assert charge_state_ratio(m_n, event, _al_ranges(), _al_pair(), min_numerator=2).valid[0]


def test_an_upper_bound_outside_the_valid_range_of_equation_14_has_no_field_bound():
    m_n, event = _events((40000, [AL_LOW]))  # CSR < 3.0 / 40000 = 7.5e-5 < 1e-4
    r = charge_state_ratio(m_n, event, _al_ranges(), _al_pair())
    assert r.bound[0] and r.csr_upper[0] < 1e-4 and np.isnan(r.field_upper[0])


@pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5])
def test_a_confidence_outside_0_1_is_refused(confidence):
    m_n, event = _events((300, [AL_LOW]))
    with pytest.raises(ValueError, match="confidence"):
        charge_state_ratio(m_n, event, _al_ranges(), _al_pair(), confidence=confidence)


def test_a_pair_without_coefficients_has_a_ratio_but_no_field():
    m_n, event = _events((300, [AL_LOW]), (40, [AL_HIGH]))
    pair = replace(_al_pair(), element="H")  # chosen by hand; H is not in the coefficient table
    r = charge_state_ratio(m_n, event, _al_ranges(), pair)
    assert r.csr[0] == pytest.approx(40 / 300) and r.a is None and np.isnan(r.field[0])


def test_a_pair_chosen_by_hand_is_counted_as_given():
    """Override: an extra range added to the denominator."""
    ranges = replace(
        _al_ranges(),
        range_lower=np.array([13.4, 26.9, 39.9]),
        range_upper=np.array([13.6, 27.1, 40.1]),
        range_species=np.array([0, 0, 0], dtype=np.int64),
    )
    m_n, event = _events((300, [AL_LOW]), (40, [AL_HIGH]), (100, [ELSEWHERE]))
    pair = replace(_al_pair(), low_ranges=(1, 2))
    assert charge_state_ratio(m_n, event, ranges, pair).low[0] == 400


def test_bins_split_the_counts_and_blocks_do_not_change_the_result(monkeypatch):
    rng = np.random.default_rng(3)
    groups = [(1, list(rng.choice([AL_LOW, AL_HIGH, ELSEWHERE], size=rng.integers(1, 4)))) for _ in range(500)]
    m_n, event = _events(*groups)

    def bins(start, stop):
        return event[start:stop] % 3 - 1  # bins 0 and 1, every third event left out

    whole = charge_state_ratio(m_n, event, _al_ranges(), _al_pair(), bins, n_bins=2)
    monkeypatch.setattr(field_module, "EVENT_BLOCK", 7)
    blocked = charge_state_ratio(m_n, event, _al_ranges(), _al_pair(), bins, n_bins=2)
    for name in ("high", "low", "csr", "csr_err", "field", "field_err"):
        np.testing.assert_array_equal(getattr(whole, name), getattr(blocked, name))
    for b in (0, 1):
        keep = event % 3 - 1 == b
        alone = charge_state_ratio(m_n[keep], event[keep], _al_ranges(), _al_pair())
        assert whole.high[b] == alone.high[0] and whole.low[b] == alone.low[0]
        assert whole.csr_err[b] == pytest.approx(alone.csr_err[0])


def test_cancel_stops_between_blocks():
    m_n, event = _events((300, [AL_LOW]), (40, [AL_HIGH]))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        charge_state_ratio(m_n, event, _al_ranges(), _al_pair(), cancel=cancel)


def _detector_dataset():
    """Left half of the detector (x < 0) CSR 0.05, right half 0.2; in the second half of the
    events the right half drops to 0.1. 2000 Al+ ions per half and part, single events; the second
    part is filled up with unranged ions to the same number of events, 4500 per part."""
    m_n, x, y = [], [], []
    for csr_left, csr_right, filler in ((0.05, 0.2, 0), (0.05, 0.1, 200)):
        for side, csr in ((-1, csr_left), (1, csr_right)):
            n_high = round(2000 * csr)
            for value in [AL_LOW] * 2000 + [AL_HIGH] * n_high + [ELSEWHERE] * (filler if side > 0 else 0):
                m_n.append(value)
                x.append(side * 5.0)
                y.append(1.0)
    m_n, x, y = (np.array(v) for v in (m_n, x, y))
    # mix the two detector halves within each part of the sequence
    first = 4500
    assert m_n.size == 2 * first
    order = np.concatenate(
        [np.random.default_rng(0).permutation(first), first + np.random.default_rng(1).permutation(m_n.size - first)]
    )
    event = np.arange(m_n.size)
    return m_n[order].astype(np.float32), event, x[order].astype(np.float32), y[order].astype(np.float32)


def test_field_map_bins_by_detector_and_sequence_and_every_ion_gets_its_bins_value():
    m_n, event, det_x, det_y = _detector_dataset()
    result = field_map(m_n, event, det_x, det_y, _al_ranges(), _al_pair(), detector_bin_size=10.0, sequence_bins=2)
    assert result.x_edges.tolist() == [-10.0, 0.0, 10.0] and result.y_edges.tolist() == [0.0, 10.0]
    assert result.shape == (2, 1, 2)
    csr = result.grid(result.result.csr)
    np.testing.assert_allclose(csr[:, 0, :], [[0.05, 0.05], [0.2, 0.1]])
    field = result.grid(result.result.field)
    assert field[1, 0, 0] > field[1, 0, 1] > field[0, 0, 0]

    per_ion = field_per_ion(result, det_x, det_y, event)
    assert per_ion.field.dtype == np.float32
    flat = result.ion_bin(det_x, det_y, event)
    np.testing.assert_array_equal(per_ion.field, result.result.field[flat].astype(np.float32))
    np.testing.assert_array_equal(per_ion.log10_csr_err, result.result.log10_csr_err[flat].astype(np.float32))


def test_field_map_bins_below_min_counts_are_nan_and_so_are_their_ions():
    """Ranged ions per bin: left 2100 in both parts, right 2400 and 2200."""
    m_n, event, det_x, det_y = _detector_dataset()
    result = field_map(m_n, event, det_x, det_y, _al_ranges(), _al_pair(), 10.0, sequence_bins=2, min_counts=2101)
    valid = result.grid(result.result.valid)
    assert valid[:, 0, :].tolist() == [[False, False], [True, True]]
    assert not result.result.bound.any()
    per_ion = field_per_ion(result, det_x, det_y, event)
    assert np.isnan(per_ion.field[det_x < 0]).all() and np.isfinite(per_ion.field[det_x > 0]).all()
    default = field_map(m_n, event, det_x, det_y, _al_ranges(), _al_pair(), 10.0, 2)
    assert default.result.min_counts == MIN_COUNTS == 100


def test_field_map_bins_without_a_numerator_are_bounds_and_their_ions_nan():
    """Left half of the detector without any Al2+: a bound there, a value on the right."""
    m_n, event, det_x, det_y = _detector_dataset()
    drop = (det_x < 0) & (m_n == AL_HIGH)
    m_n, det_x, det_y = m_n[~drop], det_x[~drop], det_y[~drop]
    event = np.arange(m_n.size)
    result = field_map(m_n, event, det_x, det_y, _al_ranges(), _al_pair(), 10.0, sequence_bins=1)
    r = result.result
    assert result.grid(r.bound)[:, 0, 0].tolist() == [True, False]
    assert result.grid(r.valid)[:, 0, 0].tolist() == [False, True]
    left = result.grid(r.csr_upper)[0, 0, 0]
    assert left == pytest.approx(-np.log(0.05) / 4000)
    assert np.isnan(result.grid(r.csr_upper)[1, 0, 0])
    per_ion = field_per_ion(result, det_x, det_y, event)
    assert np.isnan(per_ion.field[det_x < 0]).all() and np.isfinite(per_ion.field[det_x > 0]).all()


def _constant_csr_map(seed):
    """40 x 40 detector bins of 1 mm, one ion position per bin, 700 ... 3000 ions per bin (in a
    random arrangement, so the count rate varies over the detector), CSR 0.1 everywhere; single
    events in random order."""
    rng = np.random.default_rng(seed)
    totals = np.geomspace(700, 3000, 1600).round().astype(int)
    rng.shuffle(totals)
    high = rng.binomial(totals, 0.1 / 1.1)
    bin_of_ion = np.repeat(np.arange(1600), totals)
    is_high = np.arange(bin_of_ion.size) - np.repeat(np.cumsum(totals) - totals, totals) < np.repeat(high, totals)
    order = rng.permutation(bin_of_ion.size)
    bin_of_ion, is_high = bin_of_ion[order], is_high[order]
    m_n = np.where(is_high, AL_HIGH, AL_LOW).astype(np.float32)
    det_x = (bin_of_ion % 40 + 0.5).astype(np.float32)
    det_y = (bin_of_ion // 40 + 0.5).astype(np.float32)
    return m_n, np.arange(m_n.size), det_x, det_y


def _trend_z(high, low, values, valid):
    """z of the difference of the plain mean of the bin values (what a map shows) between the
    valid bins with fewer and with more than 1400 ions; error from the spread of the values."""
    total = (high + low)[valid]
    values = values[valid]
    weak, strong = values[total < 1400], values[total >= 1400]
    error = np.hypot(weak.std(ddof=1) / np.sqrt(weak.size), strong.std(ddof=1) / np.sqrt(strong.size))
    return (weak.mean() - strong.mean()) / error


def test_at_constant_csr_the_map_shows_no_trend_with_the_count_rate():
    """With a threshold on the sum of both peaks the values of weak and strong bins agree; the
    old threshold on the smaller peak (here the numerator, about 64 ... 270 counts) passes a weak
    bin only when its numerator is high and makes weak bins look higher (counter-check, computed
    from the same counts). Over 20 seeds: new |z| <= 1.7, old z >= 4.5 (measurement script outside the repository)."""
    m_n, event, det_x, det_y = _constant_csr_map(seed=3)
    result = field_map(m_n, event, det_x, det_y, _al_ranges(), _al_pair(), detector_bin_size=1.0)
    r = result.result
    assert abs(_trend_z(r.high, r.low, r.csr, r.valid)) < 3
    assert r.valid.sum() == 1600
    old_valid = np.minimum(r.high, r.low) >= 100
    assert _trend_z(r.high, r.low, r.high / r.low, old_valid) > 3


# --- background from sidebands ---------------------------------------------------------------------


def _grid_background(lower, upper, per_da):
    """Background ions evenly spread over [lower, upper), `per_da` per Da, none on a 0.2 Da
    boundary of the ranges below."""
    n = round((upper - lower) * per_da)
    return list(lower + (np.arange(n) + 0.5) / per_da)


def _with_flat_background():
    """Al+ 400 at 27.0, Al2+ 50 at 13.5, and 100 background ions per Da over 12.9-14.1 and
    26.4-27.6: 20 in each 0.2 Da range and in each of its 0.2 Da sidebands. Single events."""
    ions = [AL_LOW] * 400 + [AL_HIGH] * 50
    ions += _grid_background(12.9, 14.1, 100) + _grid_background(26.4, 27.6, 100)
    order = np.random.default_rng(0).permutation(len(ions))
    m_n = np.array(ions, dtype=np.float64)[order]
    return m_n, np.arange(m_n.size)


def test_without_a_background_the_result_is_that_of_the_ratio_over_events():
    """Background off (the default) is the code of before: CSR and its event error are those of
    ratio_over_events on the 0/1 indicators of the two charge states, to the bit, and the
    background arrays are 0 (the comparison of every array of both datasets before and after the
    change is a measurement script outside the repository)."""
    m_n, event = _with_flat_background()
    default = charge_state_ratio(m_n, event, _al_ranges(), _al_pair())
    off = charge_state_ratio(m_n, event, _al_ranges(), _al_pair(), background=None)
    high = ((m_n >= 13.4) & (m_n <= 13.6)).astype(float)
    low = ((m_n >= 26.9) & (m_n <= 27.1)).astype(float)
    expected = ratio_over_events(event, high, low)
    for r in (default, off):
        np.testing.assert_array_equal(r.csr, expected.ratio)
        np.testing.assert_array_equal(r.csr_err, expected.ratio_err)
        np.testing.assert_array_equal(r.csr_err_poisson, r.csr * np.sqrt(1 / r.high + 1 / r.low))
        assert (r.high[0], r.low[0], r.high_background[0], r.low_background[0]) == (70, 420, 0, 0)


def test_a_flat_background_is_subtracted_with_its_error():
    m_n, event = _with_flat_background()
    r = charge_state_ratio(m_n, event, _al_ranges(), _al_pair(), background=SidebandBackground())
    assert (r.high[0], r.low[0]) == (70, 420)  # gross
    assert r.high_background[0] == pytest.approx(20) and r.low_background[0] == pytest.approx(20)
    assert r.csr[0] == pytest.approx(50 / 400)
    # Poisson: V = C + sum of squared weights (40 sideband ions of weight 0.2 / 0.4 = 0.5 each)
    var_high, var_low = 70 + 40 * 0.25, 420 + 40 * 0.25
    assert r.csr_err_poisson[0] == pytest.approx(50 / 400 * np.sqrt(var_high / 50**2 + var_low / 400**2))
    # over events: the same ratio estimator with every sideband ion weighted -0.5
    in_high_side = ((m_n >= 13.2) & (m_n < 13.4)) | ((m_n > 13.6) & (m_n <= 13.8))
    in_low_side = ((m_n >= 26.7) & (m_n < 26.9)) | ((m_n > 27.1) & (m_n <= 27.3))
    z = ((m_n >= 13.4) & (m_n <= 13.6)) - 0.5 * in_high_side
    n = ((m_n >= 26.9) & (m_n <= 27.1)) - 0.5 * in_low_side
    expected = ratio_over_events(event, z.astype(float), n.astype(float))
    assert r.csr_err[0] == pytest.approx(expected.ratio_err[0])
    assert r.csr_err[0] > charge_state_ratio(m_n[(m_n == AL_LOW) | (m_n == AL_HIGH)], np.arange(450), _al_ranges(), _al_pair()).csr_err[0]
    assert r.field[0] == pytest.approx(field_from_csr(0.125, *_al()))


def test_sidebands_of_their_own_width_and_gap_per_range():
    """A gap of 0.3 Da and 0.4 Da wide sidebands for the Al+ range only: same flat background,
    same estimate there; the Al2+ range keeps the default."""
    m_n, event = _with_flat_background()
    background = SidebandBackground(per_range={1: (0.4, 0.1)})
    left, right, weight = background.sidebands(_al_ranges(), 1)
    assert left == pytest.approx((26.4, 26.8)) and right == pytest.approx((27.2, 27.6)) and weight == pytest.approx(0.25)
    r = charge_state_ratio(m_n, event, _al_ranges(), _al_pair(), background=background)
    assert r.low_background[0] == pytest.approx(20) and r.csr[0] == pytest.approx(0.125)
    with pytest.raises(ValueError, match="sideband"):
        SidebandBackground(width=0).sidebands(_al_ranges(), 0)


def test_background_per_bin_and_a_net_numerator_of_zero_gives_a_bound():
    """Bin 0: as above. Bin 1: only background under the Al2+ range (no Al2+ ions)."""
    m_n, _ = _with_flat_background()
    second = np.concatenate([[AL_LOW] * 400, _grid_background(12.9, 14.1, 100), _grid_background(26.4, 27.6, 100)])
    all_m = np.concatenate([m_n, second])
    all_event = np.arange(all_m.size)
    first = m_n.size

    def bins(start, stop):
        return (np.arange(start, stop) >= first).astype(np.int64)

    r = charge_state_ratio(all_m, all_event, _al_ranges(), _al_pair(), bins, 2, background=SidebandBackground())
    assert r.csr[0] == pytest.approx(0.125) and r.valid[0]
    assert r.high[1] == 20 and r.high_background[1] == pytest.approx(20)
    assert r.bound[1] and not r.valid[1] and np.isnan(r.csr[1])
    assert r.csr_upper[1] == pytest.approx(gammaincinv(21, 0.95) / 400)  # gross numerator, net denominator


def test_field_map_takes_the_background():
    m_n, event = _with_flat_background()
    det = np.where(np.arange(m_n.size) % 2 == 0, -5.0, 5.0)
    plain = field_map(m_n, event, det, np.ones(m_n.size), _al_ranges(), _al_pair(), 10.0, min_counts=0)
    with_bg = field_map(m_n, event, det, np.ones(m_n.size), _al_ranges(), _al_pair(), 10.0, min_counts=0, background=SidebandBackground())
    assert np.all(with_bg.result.high_background > 0) and np.all(plain.result.high_background == 0)
    np.testing.assert_allclose(with_bg.result.high_background.sum(), 20)
    assert np.nansum(with_bg.result.high - with_bg.result.high_background) == pytest.approx(50)


def test_sideband_conflicts_find_ranges_and_ions_in_the_sidebands():
    sb, sbte = (("Sb", 1),), (("Sb", 1), ("Te", 1))
    ranges = RrngData(
        species_names=["Sb", "SbTe"],
        species_colors=[None, None],
        species_composition=[sb, sbte],
        n_atoms=np.array([1, 2], dtype=np.int64),
        range_lower=np.array([60.33, 61.35, 120.64, 121.45, 124.3]),
        range_upper=np.array([60.62, 61.60, 121.06, 121.55, 124.7]),
        range_species=np.array([0, 0, 0, 1, 1], dtype=np.int64),
        overlaps=[],
    )
    pair = ChargeStatePair("Sb", 1, (121,), low_ranges=(2,), high_ranges=(0,))
    conflicts = sideband_conflicts(ranges, pair, SidebandBackground(width=0.42))
    on_121 = [c for c in conflicts if c.range_index == 2 and c.side == "right"]
    kinds = {(c.kind, c.what) for c in on_121}
    assert ("range", "SbTe 121.450-121.550") in kinds  # the right sideband reaches 121.06 + 0.42 = 121.48
    assert any(c.kind == "ion" and c.what == "121Sb 122Te 2+" for c in on_121)  # SbTe 2+ is an ion of the file, 121.40 Da
    assert all(c.abundance >= 1e-3 for c in conflicts)
    clean = sideband_conflicts(_al_ranges(), _al_pair(), SidebandBackground())
    assert clean == []
