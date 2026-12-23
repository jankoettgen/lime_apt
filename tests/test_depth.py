"""Tests for `lime_apt.analysis.depth`: the direction of z per dataset and the depth of sections."""

from __future__ import annotations

import numpy as np
import pytest

from lime_apt.analysis.depth import (
    CONVENTION_SIGN,
    MIN_CORRELATION,
    depth_direction,
    profile_over_depth,
    section_depths,
)


def test_z_falling_with_the_ion_sequence_is_read_as_depth_from_the_top_down():
    """As in all four files examined: z falls from about 0, the first ions are the top."""
    z = -np.linspace(0.0, 50.0, 1000)
    direction = depth_direction(z)
    assert direction.sign == -1.0 and direction.correlation < -0.99 and not direction.assumed
    top = direction.top(z.min(), z.max())
    depth = direction.depth(z, top)
    assert depth[0] == 0.0 and depth[-1] == pytest.approx(50.0) and np.all(np.diff(depth) >= 0)


def test_z_rising_with_the_ion_sequence_is_read_the_other_way_round():
    """A reconstruction with z rising: the first ions are the top, at the smallest z; depth grows
    with z, from 0 at the first ions -- wherever z starts."""
    z = np.linspace(-300.0, -250.0, 1000)
    direction = depth_direction(z)
    assert direction.sign == 1.0 and direction.correlation > 0.99 and not direction.assumed
    depth = direction.depth(z, direction.top(z.min(), z.max()))
    assert depth[0] == 0.0 and depth[-1] == pytest.approx(50.0) and np.all(np.diff(depth) >= 0)


def test_a_weak_correlation_takes_the_convention_and_says_so():
    rng = np.random.default_rng(0)
    z = rng.uniform(0.0, 200.0, 5000)  # no relation to the sequence at all
    direction = depth_direction(z)
    assert abs(direction.correlation) < MIN_CORRELATION
    assert direction.assumed and direction.sign == CONVENTION_SIGN == -1.0
    assert "assumed" in direction.describe() and "too weak" in direction.describe()
    # a z that hardly follows the sequence: r around 0.3
    k = np.arange(5000)
    weak = depth_direction(0.3 * k + rng.normal(0.0, 0.3 * 5000 * 0.9, 5000))
    assert weak.assumed and weak.sign == CONVENTION_SIGN
    # no usable z at all
    assert depth_direction(np.full(10, 3.0)).assumed and depth_direction(np.array([1.0])).assumed
    assert depth_direction(np.full(10, np.nan)).assumed


def test_the_correlation_is_read_from_a_sample_of_a_large_dataset():
    z = -np.linspace(0.0, 700.0, 1_000_000)
    direction = depth_direction(z, max_samples=1000)
    assert direction.sign == -1.0 and direction.correlation < -0.99


def test_section_depths_are_the_mean_smallest_and_largest_depth_of_the_ions_of_each_section():
    # 10 events of 2 ions, depth 0, 1, ..., 19 (z = -depth); 5 sections of 2 events = 4 ions each
    event = np.repeat(np.arange(10), 2)
    z = -np.arange(20, dtype=float)
    result = section_depths(z, event, 5)
    assert result.mean == pytest.approx([1.5, 5.5, 9.5, 13.5, 17.5])
    assert result.low == pytest.approx([0, 4, 8, 12, 16])
    assert result.high == pytest.approx([3, 7, 11, 15, 19])
    assert result.direction.sign == -1.0 and not result.direction.assumed


def test_section_depths_of_a_dataset_whose_z_rises_start_at_zero_and_grow_with_the_sections():
    event = np.repeat(np.arange(10), 2)
    z = 100.0 + np.arange(20, dtype=float)  # rising, and not starting at 0
    result = section_depths(z, event, 5)
    assert result.direction.sign == 1.0
    assert result.mean == pytest.approx([1.5, 5.5, 9.5, 13.5, 17.5])
    assert result.low == pytest.approx([0, 4, 8, 12, 16]) and result.high == pytest.approx([3, 7, 11, 15, 19])


def test_a_section_without_a_finite_z_has_no_depth_and_one_section_is_the_whole_measurement():
    event = np.repeat(np.arange(4), 2)
    z = -np.arange(8, dtype=float)
    z[4:6] = np.nan
    result = section_depths(z, event, 4)
    assert np.isnan(result.mean[2]) and np.isnan(result.low[2]) and np.isnan(result.high[2])
    whole = section_depths(-np.arange(8, dtype=float), event, 1)
    assert whole.low[0] == 0 and whole.high[0] == 7 and whole.mean[0] == pytest.approx(3.5)
    nothing = section_depths(np.full(8, np.nan), event, 2)
    assert np.isnan(nothing.mean).all()


def test_sections_over_several_blocks_agree_with_one_block(monkeypatch):
    from lime_apt.analysis import depth

    rng = np.random.default_rng(1)
    event = np.repeat(np.arange(500), rng.integers(1, 4, 500))
    z = -np.cumsum(rng.random(event.size))
    whole = section_depths(z, event, 7)
    monkeypatch.setattr(depth, "EVENT_BLOCK", 37)
    blocked = section_depths(z, event, 7)
    for a, b in zip((whole.mean, whole.low, whole.high), (blocked.mean, blocked.low, blocked.high), strict=True):
        assert a == pytest.approx(b)


def test_a_profile_along_falling_z_is_turned_to_run_from_the_top_down():
    """Along z the bins run from the most negative z (the deepest) to 0 (the top); over the depth
    they run from 0 down, the values in the same new order."""
    edges = np.array([-30.0, -20.0, -10.0, 0.0])
    depth_edges, values, counts = profile_over_depth(edges, np.array([0.9, 0.5, 0.1]), np.array([7, 8, 9]))
    assert depth_edges.tolist() == [0.0, 10.0, 20.0, 30.0]
    assert values.tolist() == [0.1, 0.5, 0.9] and counts.tolist() == [9, 8, 7]
    assert np.all(np.diff(depth_edges) > 0)


def test_a_profile_along_rising_z_already_runs_from_the_top_down_and_only_starts_at_zero():
    direction = depth_direction(np.linspace(-300.0, -250.0, 1000))
    edges = np.array([-300.0, -290.0, -280.0, -270.0])
    depth_edges, values = profile_over_depth(edges, np.array([0.1, 0.5, 0.9]), direction=direction)
    assert depth_edges.tolist() == [0.0, 10.0, 20.0, 30.0]
    assert values.tolist() == [0.1, 0.5, 0.9]


@pytest.mark.parametrize("block", [None, 997])
def test_the_depth_range_of_a_section_is_between_the_0_1_and_99_9_percent_quantiles(monkeypatch, block):
    """Artificial outliers: 10 000 ions in each of two sections, depths uniform over 0-100 and
    100-200 nm, plus three ions per section 5000 nm deep. The smallest and largest depth reach the
    outliers; the quantile range does not, and agrees with numpy's quantiles of the same depths to
    the histogram's resolution. Every ion stays in its section."""
    from lime_apt.analysis import depth

    if block is not None:
        monkeypatch.setattr(depth, "EVENT_BLOCK", block)
    rng = np.random.default_rng(3)
    first = np.sort(rng.uniform(0.0, 100.0, 10_000))
    second = np.sort(rng.uniform(100.0, 200.0, 10_000))
    first[5000:5003] = 5000.0
    second[5000:5003] = 5000.0
    values = np.concatenate([first, second])
    z = -values  # falls with the measurement: depth = -z, top at the shallowest ion
    event = np.arange(values.size)
    result = section_depths(z, event, 2, quantiles=True)
    top = values.min()
    for s, part in enumerate((first, second)):
        resolution = (part.max() - part.min()) / depth.QUANTILE_BINS
        expected = np.quantile(part - top, depth.RANGE_QUANTILES)
        assert result.q_low[s] == pytest.approx(expected[0], abs=2 * resolution)
        assert result.q_high[s] == pytest.approx(expected[1], abs=2 * resolution)
        assert result.high[s] == pytest.approx(5000.0 - top)
        assert result.q_high[s] < 201.0
        assert result.mean[s] == pytest.approx(np.mean(part - top))


def test_quantiles_are_computed_only_when_asked_for():
    event = np.repeat(np.arange(10), 2)
    result = section_depths(-np.arange(20, dtype=float), event, 5)
    assert result.q_low is None and result.q_high is None
    asked = section_depths(-np.arange(20, dtype=float), event, 5, quantiles=True)
    assert np.all(asked.low <= asked.q_low) and np.all(asked.q_high <= asked.high)
