"""Tests for lime_apt.analysis.correlation.correlation_histogram and epos_correlation_fields."""

import numpy as np

from lime_apt.analysis.correlation import (
    correlation_axis,
    correlation_histogram,
    epos_correlation_fields,
)
from lime_apt.io.epos import EposData


def test_occupied_bins_match_hand_computation():
    # bins=2, range=(0,10) -> edges [0,5,10]: a in {1,2,3}->bin0, 8->bin1;
    # b in {1,3}->bin0, {8,9}->bin1
    # pairs: (1,1)->(0,0) (2,9)->(0,1) (3,3)->(0,0) (8,8)->(1,1)
    a = np.array([1, 2, 3, 8])
    b = np.array([1, 9, 3, 8])

    result = correlation_histogram(a, b, 2, (0, 10), 2, (0, 10))

    assert list(result.a_edges) == [0, 5, 10]
    assert list(result.b_edges) == [0, 5, 10]
    assert result.counts.tolist() == [[2, 1], [0, 1]]
    assert result.counts.sum() == 4


def test_not_symmetrized():
    # unlike SaxeyHistogram, a single (a, b) entry does not also add (b, a)
    a = np.array([1.0])
    b = np.array([9.0])

    result = correlation_histogram(a, b, 2, (0, 10), 2, (0, 10))

    assert result.counts[0, 1] == 1
    assert result.counts[1, 0] == 0


def test_epos_correlation_fields_names_and_derived_radius():
    data = EposData(
        x=np.array([1.0, 2.0]),
        y=np.array([1.0, 2.0]),
        z=np.array([1.0, 2.0]),
        m_n=np.array([10.0, 20.0]),
        tof=np.array([100.0, 200.0]),
        v_dc=np.array([5000.0, 5000.0]),
        v_pulse=np.array([100.0, 100.0]),
        det_x=np.array([3.0, 0.0]),
        det_y=np.array([4.0, 0.0]),
        pslep=np.array([1, 0]),
        ipp=np.array([2, 0]),
        mult=np.array([2, 2]),
        event=np.array([0, 0]),
    )

    fields = epos_correlation_fields(data)

    assert set(fields) == {
        "x", "y", "z", "det_x", "det_y", "multiplicity", "pslep",
        "detector_radius", "voltage", "mass", "tof",
    }
    assert np.array_equal(fields["mass"], data.m_n)
    assert np.array_equal(fields["voltage"], data.v_dc)
    assert np.array_equal(fields["multiplicity"], data.mult)
    # hypot(3,4)=5, hypot(0,0)=0
    assert list(fields["detector_radius"]) == [5.0, 0.0]


def test_epos_correlation_fields_forward_fills_pslep_within_event():
    # pslep is only recorded on an event's first ion (CONTRIBUTING.md, "Code conventions"); every later ion of the same event is 0
    # in the raw file and must be forward-filled to the event's true
    # value here, not left at 0 (which would make every multi-hit event's
    # later ions look like a zero pulse gap regardless of the truth).
    data = EposData(
        x=np.zeros(4), y=np.zeros(4), z=np.zeros(4),
        m_n=np.zeros(4), tof=np.zeros(4),
        v_dc=np.zeros(4), v_pulse=np.zeros(4),
        det_x=np.zeros(4), det_y=np.zeros(4),
        pslep=np.array([42, 0, 0, 7]),
        ipp=np.array([3, 0, 0, 1]),
        mult=np.array([3, 3, 3, 1]),
        event=np.array([0, 0, 0, 1]),
    )

    fields = epos_correlation_fields(data)

    assert list(fields["pslep"]) == [42, 42, 42, 7]


def test_epos_correlation_fields_feed_correlation_histogram():
    data = EposData(
        x=np.array([1.0, 2.0, 3.0]),
        y=np.array([1.0, 2.0, 3.0]),
        z=np.array([1.0, 2.0, 3.0]),
        m_n=np.array([1.0, 2.0, 8.0]),
        tof=np.array([100.0, 200.0, 300.0]),
        v_dc=np.array([5000.0, 5000.0, 5000.0]),
        v_pulse=np.array([100.0, 100.0, 100.0]),
        det_x=np.array([0.0, 0.0, 0.0]),
        det_y=np.array([0.0, 0.0, 0.0]),
        pslep=np.array([1, 0, 1]),
        ipp=np.array([2, 0, 1]),
        mult=np.array([2, 2, 1]),
        event=np.array([0, 0, 1]),
    )
    fields = epos_correlation_fields(data)

    result = correlation_histogram(
        fields["mass"].astype(float), fields["multiplicity"].astype(float),
        2, (0, 10), 3, (0, 3),
    )

    assert result.counts.sum() == 3


# --- Axes that count every value (issue #99) --------------------------------------------------


def _histogram_over_axes(a, b, n_a, n_b, integer_a=False, integer_b=False):
    axis_a = correlation_axis(a, n_a, integer_a)
    axis_b = correlation_axis(b, n_b, integer_b)
    return correlation_histogram(
        a, b, axis_a.n_bins, axis_a.range, axis_b.n_bins, axis_b.range, close_last_bin=True
    )


def test_values_at_the_maximum_of_either_field_are_counted():
    rng = np.random.default_rng(1)
    a = rng.uniform(0, 10, 1000)
    b = rng.uniform(-5, 5, 1000)
    a[:7] = a.max()  # seven ions exactly at the maximum of a
    b[3:12] = b.max()
    result = _histogram_over_axes(a, b, 200, 200)
    assert result.counts.sum() == 1000


def test_float32_values_at_the_maximum_are_counted():
    rng = np.random.default_rng(2)
    a = (rng.uniform(0, 1, 5000) * 3000 + 4000).astype(np.float32)
    b = rng.uniform(0, 1, 5000).astype(np.float32)
    a[a > np.float32(6990)] = a.max()
    result = _histogram_over_axes(a, b, 200, 200)
    assert result.counts.sum() == 5000


def test_a_field_with_a_single_value_is_counted_at_its_minimum():
    a = np.full(10, 3.0)
    b = np.arange(10, dtype=float)
    result = _histogram_over_axes(a, b, 20, 5)
    assert result.counts.sum() == 10


def test_integer_axis_with_fewer_values_than_bins_has_one_bin_per_integer():
    mult = np.array([1, 1, 2, 2, 2, 5, 15])
    axis = correlation_axis(mult, 200, integer=True)
    assert axis.n_bins == 15
    assert axis.range == (0.5, 15.5)
    assert axis.integers_per_bin == 1
    result = _histogram_over_axes(mult, mult, 200, 200, True, True)
    assert result.counts.sum() == 7
    assert list(result.a_edges) == [k + 0.5 for k in range(15 + 1)]
    assert result.counts[14, 14] == 1  # the highest multiplicity is no longer dropped
    assert result.counts[0, 0] == 2


def test_integer_axis_with_more_values_than_bins_has_equal_whole_number_widths():
    values = np.arange(0, 1000)  # 1000 integers, at most 200 bins -> width 5, 200 bins
    axis = correlation_axis(values, 200, integer=True)
    assert (axis.n_bins, axis.integers_per_bin) == (200, 5)
    values = np.arange(0, 1001)  # 1001 integers -> width 6, ceil(1001 / 6) = 167 bins
    axis = correlation_axis(values, 200, integer=True)
    assert (axis.n_bins, axis.integers_per_bin) == (167, 6)
    result = _histogram_over_axes(values, values, 200, 200, True, True)
    edges = result.a_edges
    assert edges[0] == -0.5
    assert np.allclose(np.diff(edges), 6)
    counts = result.counts.sum(axis=1)
    assert counts.sum() == 1001
    assert np.all(counts[:-1] == 6)  # every bin holds the same number of integers
    assert counts[-1] == 5  # the last bin reaches past the data


def test_integer_axis_never_has_more_bins_than_set():
    rng = np.random.default_rng(3)
    for n_values in (2, 3, 7, 99, 100, 101, 199, 200, 201, 5000, 123_457):
        for n_bins in (2, 10, 50, 200):
            values = np.array([4, 4 + n_values - 1])
            axis = correlation_axis(values, n_bins, integer=True)
            assert axis.n_bins <= n_bins
            assert axis.range[1] - axis.range[0] == axis.n_bins * axis.integers_per_bin
            assert axis.range[0] == 3.5
            assert axis.range[1] >= 4 + n_values - 0.5
    del rng


def test_continuous_axis_range_is_exactly_min_to_max():
    axis = correlation_axis(np.array([1.0, 5.0, 3.0]), 10)
    assert axis.n_bins == 10 and axis.integers_per_bin is None
    assert axis.range == (1.0, 5.0)
    assert correlation_axis(np.array([3.0, 3.0]), 10).range == (3.0, 4.0)
    # a continuous field of whole numbers is still binned continuously: `integer` is stated
    assert correlation_axis(np.arange(601, dtype=float), 200).range == (0.0, 600.0)


def _old_and_new(a, b, na, nb):
    """The counts of the old call (range (min, max), half-open) and of the new one."""
    range_a, range_b = (float(a.min()), float(a.max())), (float(b.min()), float(b.max()))
    old = correlation_histogram(a, b, na, range_a, nb, range_b)
    new = correlation_histogram(a, b, na, range_a, nb, range_b, close_last_bin=True)
    return old, new, range_a, range_b


def _cases():
    rng = np.random.default_rng(7)
    n = 20_000
    a, b = rng.normal(size=n), rng.uniform(size=n)
    yield "float64", a, b
    yield "float32", a.astype(np.float32), (b * 5000).astype(np.float32)
    a30 = a.copy()
    a30[rng.random(n) < 0.3] = a.max()  # about 30 % of one axis exactly at its maximum
    yield "30 % of a at max", a30, b
    ac, bc = a.copy(), b.copy()
    ac[17], bc[17] = ac.max() + 1.0, bc.max() + 1.0  # both maxima at the same ion
    yield "corner", ac, bc
    ad = np.round(a, 1).astype(np.float32)  # discrete: many ions at the maximum on both axes
    yield "discrete float32", ad, np.round(b, 1).astype(np.float32)


def test_closing_the_last_bin_changes_only_the_last_row_and_column_and_counts_every_ion():
    for name, a, b in _cases():
        for na, nb in ((200, 200), (37, 11)):
            old, new, _, _ = _old_and_new(a, b, na, nb)
            assert new.counts.sum() == a.size, name
            assert old.counts.sum() < a.size, name  # the old state did lose ions
            diff = new.counts != old.counts
            assert not diff[:-1, :-1].any(), name
            assert np.all(new.counts >= old.counts), name
            np.testing.assert_array_equal(new.a_edges, old.a_edges)


def test_closing_the_last_bin_equals_numpy_histogram2d():
    for name, a, b in _cases():
        for na, nb in ((200, 200), (37, 11)):
            _, new, range_a, range_b = _old_and_new(a, b, na, nb)
            reference, _, _ = np.histogram2d(
                np.asarray(a, np.float64), np.asarray(b, np.float64), bins=[na, nb], range=[range_a, range_b]
            )
            np.testing.assert_array_equal(new.counts, reference)


def test_many_ions_at_the_maximum_and_the_corner():
    rng = np.random.default_rng(8)
    a = rng.uniform(0, 10, 1000)
    b = rng.uniform(0, 10, 1000)
    a[rng.random(1000) < 0.3] = 10.0  # ~30 % at the maximum of a (and a.max() is 10)
    a[0] = 10.0
    b[0] = 10.0  # ion 0: both axes at their maximum
    _, new, _, _ = _old_and_new(a, b, 20, 20)
    assert new.counts.sum() == 1000
    at_a_max = int((a == 10.0).sum())
    assert at_a_max > 250
    assert new.counts[-1, :].sum() >= at_a_max  # every ion at a's maximum sits in the last row
    assert new.counts[-1, -1] >= 1  # the corner ion


def test_closing_the_last_bin_leaves_the_input_alone_and_keeps_an_ion_outside_the_other_range():
    a = np.array([0.0, 5.0, 10.0, 10.0])
    b = np.array([0.0, 5.0, 3.0, 99.0])  # the last ion: a at the maximum, b out of range
    a_before, b_before = a.copy(), b.copy()
    result = correlation_histogram(a, b, 2, (0.0, 10.0), 2, (0.0, 10.0), close_last_bin=True)
    np.testing.assert_array_equal(a, a_before)
    np.testing.assert_array_equal(b, b_before)
    assert result.counts.tolist() == [[1, 0], [1, 1]]
    assert list(result.a_edges) == [0.0, 5.0, 10.0]  # exactly min and max
