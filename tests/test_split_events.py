"""Tests for lime_apt.analysis.split_events (issue #28): the diagnosis of bursts written as two events.

The comparison with the reference implementation is in `tests/test_reference.py`.
"""

import numpy as np
import pytest

from lime_apt.analysis.split_events import DEFAULT_CLASSES, split_event_diagnosis


def _ions(sizes, gaps, hits):
    """Per-ion `tof`, `event`, `pslep` from per-event sizes, pulse gaps and lists of flight times."""
    sizes = np.asarray(sizes)
    event = np.repeat(np.arange(sizes.size), sizes)
    starts = np.cumsum(sizes) - sizes
    pslep = np.zeros(event.size, dtype=np.uint32)
    pslep[starts] = gaps
    tof = np.concatenate([np.asarray(h, dtype=np.float32) for h in hits])
    assert tof.size == event.size
    return tof, event, pslep


def test_hand_computed_case():
    """Seven events. Predecessors of one hit: events 0, 2, 3, 5 (event 6 has no successor).

    pairs (predecessor -> follower), gap of the follower, first hit of the follower - last hit of
    the predecessor:
      0 -> 1: gap 1, 130 - 100 = +30
      2 -> 3: gap 1, 100 - 400 = -300
      3 -> 4: gap 5, 220 - 100 = +120      (2 to 10 pulses later)
      5 -> 6: gap 1, 500 - 510 = -10
    and of two hits: 1 -> 2: gap 3, 400 - 300 = +100; 4 -> 5: gap 1, 510 - 250 = +260.
    """
    tof, event, pslep = _ions(
        [1, 2, 1, 1, 2, 1, 1],
        [9, 1, 3, 1, 5, 1, 1],
        [[100], [130, 300], [400], [100], [220, 250], [510], [500]],
    )
    r = split_event_diagnosis(tof, event, pslep, classes=((1, 1), (2, 2), (3, None)), window_ns=50, n_blocks=2, mixes=1)
    assert r.class_low.tolist() == [1, 2, 3] and r.class_high.tolist() == [1, 2, -1]
    assert r.n_predecessors.tolist() == [4, 2, 0]
    assert r.n_pairs.tolist() == [3, 1, 0]
    assert r.n_pairs_later.tolist() == [1, 1, 0]
    assert r.next_pulse_fraction[:2] == pytest.approx([3 / 4, 1 / 2])
    assert np.isnan(r.next_pulse_fraction[2])
    # class 1: differences +30, -300, -10 -> entirely later 1/3, within [0, 50) 1/3, before [-50, 0) 1/3
    assert r.entirely_later[0] == pytest.approx(1 / 3)
    assert r.within[0] == pytest.approx(1 / 3)
    assert r.before[0] == pytest.approx(1 / 3)
    assert r.entirely_later_later[0] == 1.0 and r.within_later[0] == 0.0  # +120
    # class 2: +260 measured, +100 later
    assert r.entirely_later[1] == 1.0 and r.within[1] == 0.0
    # histogram: bins of 10 ns from -500; +30 is bin 53, -300 bin 20, -10 bin 49
    assert r.bin_edges[0] == -500 and r.bin_edges[-1] == 500 and r.bin_edges.size == 101
    expected = np.zeros(100)
    expected[[53, 20, 49]] = 1
    assert np.array_equal(r.histogram[0], expected)
    assert r.histogram[1][76] == 1 and r.histogram[1].sum() == 1
    assert r.histogram_later[0][62] == 1 and r.histogram_later[1][60] == 1


def test_window_edges_are_lower_inclusive_upper_exclusive():
    """Difference exactly 0 counts as within the window but not as entirely later; exactly
    `window_ns` is outside; exactly -`window_ns` counts as before."""
    tof, event, pslep = _ions([1] * 8, [9, 1, 9, 1, 9, 1, 9, 1], [[100], [100], [100], [150], [100], [50], [100], [149]])
    r = split_event_diagnosis(tof, event, pslep, classes=((1, 1),), window_ns=50, n_blocks=2)
    # direct pairs: 0, +50, -50, +49
    assert r.n_pairs[0] == 4
    assert r.entirely_later[0] == pytest.approx(2 / 4)
    assert r.within[0] == pytest.approx(2 / 4)  # 0 and +49
    assert r.before[0] == pytest.approx(1 / 4)  # -50


def _random_events(rng, n_events, split_share):
    """Independent events with sorted flight times; a share `split_share` of the events of 8 hits
    is followed in the next pulse by an event that starts 5 to 40 ns after their last hit."""
    sizes = rng.choice([1, 2, 3, 8], size=n_events, p=[0.5, 0.25, 0.1, 0.15])
    gaps = rng.choice([1, 2, 5, 40], size=n_events, p=[0.3, 0.2, 0.2, 0.3])
    hits = [np.sort(rng.uniform(500.0, 3000.0, m)) for m in sizes]
    planted = 0
    for e in range(1, n_events):
        if sizes[e - 1] == 8 and rng.random() < split_share:
            start = hits[e - 1][-1] + rng.uniform(5.0, 40.0)
            hits[e] = start + np.sort(rng.uniform(0.0, 300.0, sizes[e]))
            hits[e][0] = start
            gaps[e] = 1
            planted += 1
    return _ions(sizes, gaps, hits), sizes, gaps, planted


CLASSES = ((1, 1), (2, 3), (8, 8))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_excess_for_independent_events(seed):
    (tof, event, pslep), _, _, _ = _random_events(np.random.default_rng(seed), 30_000, split_share=0.0)
    r = split_event_diagnosis(tof, event, pslep, classes=CLASSES, seed=seed)
    assert np.all(r.n_pairs > 1000)
    assert np.all(np.abs(r.excess) < 4 * r.excess_err), (r.excess, r.excess_err)
    assert np.all(r.excess_err < 0.01)
    # Measured and both controls agree on the two shares.
    assert r.entirely_later == pytest.approx(r.entirely_later_shuffled, abs=0.03)
    assert r.entirely_later == pytest.approx(r.entirely_later_later, abs=0.03)
    assert r.before == pytest.approx(r.before_shuffled, abs=0.01)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_planted_split_bursts_are_found_in_their_class_only(seed):
    """40 % of the events of 8 hits get a continuation in the next pulse. Among the following
    events of that class the planted ones are `planted / n_pairs`; the excess must recover that
    share (the planted ones all start within the window), and the other classes show nothing."""
    (tof, event, pslep), _, _, planted = _random_events(np.random.default_rng(seed), 30_000, split_share=0.4)
    r = split_event_diagnosis(tof, event, pslep, classes=CLASSES, seed=seed)
    share = planted / r.n_pairs[2]
    assert 0.4 < share < 0.75
    # Independent pairs fall into the window as often as the control does, planted ones always:
    # excess = share * (1 - control share), a little below the planted share.
    expected = share * (1 - r.within_shuffled[2])
    assert r.excess[2] == pytest.approx(expected, abs=4 * r.excess_err[2])
    assert r.excess[2] > 20 * r.excess_err[2]
    assert np.all(np.abs(r.excess[:2]) < 4 * r.excess_err[:2])
    # The signature: more pairs after the end of the predecessor, fewer before it.
    assert r.within[2] > r.within_shuffled[2] + 0.3
    assert r.before[2] < r.before_shuffled[2]
    assert r.entirely_later[2] > r.entirely_later_shuffled[2] + 0.2
    # The later control (2 to 10 pulses) knows nothing of it. The shuffled control does: its
    # following events include the planted second parts, which start late, so it has more pairs
    # in the window than independent events would. That is what makes the excess a lower bound.
    assert r.within_later[2] < 0.02 < r.within_shuffled[2]
    # More events of 8 hits have an event in the next pulse than events of other sizes.
    assert r.next_pulse_fraction[2] > r.next_pulse_fraction[0] + 0.2
    # The histogram holds the planted pairs in the bins from 0 to 50 ns.
    after = (r.bin_edges[:-1] >= 0) & (r.bin_edges[:-1] < 50)
    assert r.histogram[2][after].sum() == pytest.approx(r.within[2] * r.n_pairs[2])
    assert r.histogram_shuffled[2].sum() <= r.n_pairs_shuffled[2] + 1e-9


def test_same_seed_same_control_other_seed_other_control():
    (tof, event, pslep), _, _, _ = _random_events(np.random.default_rng(5), 5_000, split_share=0.3)
    a = split_event_diagnosis(tof, event, pslep, classes=CLASSES, seed=1)
    b = split_event_diagnosis(tof, event, pslep, classes=CLASSES, seed=1)
    c = split_event_diagnosis(tof, event, pslep, classes=CLASSES, seed=2)
    assert np.array_equal(a.histogram_shuffled, b.histogram_shuffled) and np.array_equal(a.excess, b.excess)
    assert not np.array_equal(a.histogram_shuffled, c.histogram_shuffled)
    assert np.array_equal(a.histogram, c.histogram)  # the measured part does not depend on the seed
    assert a.within == pytest.approx(c.within)


def test_late_ions_per_multiplicity():
    """Threshold: the 90 % quantile of all flight times. 20 single events at 1..20 ns and five
    events of 4 hits at 100 ns (20 ions): of 40 ions the 90 % quantile lies at 100 ns, so no ion
    is later than it... made uneven on purpose: two of the events of 4 have one hit at 200 ns."""
    hits = [[float(t)] for t in range(1, 21)] + [[100, 100, 100, 100]] * 3 + [[100, 100, 100, 200]] * 2
    tof, event, pslep = _ions([1] * 20 + [4] * 5, [3] * 25, hits)
    r = split_event_diagnosis(tof, event, pslep, n_blocks=2)
    assert r.late_threshold_ns == pytest.approx(100.0)
    assert r.multiplicities.tolist() == [1, 4]
    # multiplicity 1: none later; multiplicity 4: 2 of 20 ions
    assert r.late_fraction == pytest.approx([0.0, 0.1])
    # error over events: z = (0, 0, 0, 1, 1), p = 0.1, m = 4: sum((z - 0.4)^2) = 3 * 0.16 + 2 * 0.36 = 1.2
    assert r.late_fraction_err[1] == pytest.approx(np.sqrt(5 / 4 * 1.2) / 20)
    assert r.late_fraction_err[0] == 0.0


def test_default_classes_and_overlapping_classes():
    (tof, event, pslep), _, _, _ = _random_events(np.random.default_rng(7), 5_000, split_share=0.3)
    r = split_event_diagnosis(tof, event, pslep)
    assert r.class_low.tolist() == [low for low, _ in DEFAULT_CLASSES]
    both = split_event_diagnosis(tof, event, pslep, classes=((8, 8), (8, None), (1, None)))
    assert both.n_pairs[0] == both.n_pairs[1]  # no event above 8 hits here
    assert both.within[0] == pytest.approx(both.within[1])
    assert both.n_predecessors[2] == np.unique(event).size - 1


@pytest.mark.parametrize(
    "kwargs",
    [{"window_ns": 0}, {"mixes": 0}, {"n_blocks": 1}, {"classes": ((0, 3),)}, {"classes": ((5, 3),)}, {"bin_width_ns": 5000.0}],
)
def test_invalid_arguments_rejected(kwargs):
    tof, event, pslep = _ions([1, 1], [1, 1], [[1.0], [2.0]])
    with pytest.raises(ValueError):
        split_event_diagnosis(tof, event, pslep, **kwargs)
