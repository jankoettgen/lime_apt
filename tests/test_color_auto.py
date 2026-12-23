"""The "auto" color range is a robust percentile of the data, not its extremes (issue #45).

A handful of extreme bins (a self-mass node at +-1000 sigma on a large dataset) used to set the
whole scale, and the structures a few tens of sigma high vanished into one color. Every 2D view
takes its "auto" range from `auto_range` / `auto_half_width`, computed over the finite bins that
have data only.
"""

import numpy as np
import pytest

from lime_apt.app._color_levels_common import (
    AUTO_PERCENTILE,
    auto_half_width,
    auto_range,
)


def _significance_image(seed=0, n=100, extremes=(1000.0, -1000.0, 900.0, -800.0, 700.0)):
    """A broad background of +-20 with a few extreme bins."""
    rng = np.random.default_rng(seed)
    image = rng.uniform(-20.0, 20.0, size=(n, n))
    flat = image.reshape(-1)
    flat[rng.choice(flat.size, len(extremes), replace=False)] = extremes
    return image


def test_the_percentile_is_a_named_constant():
    assert AUTO_PERCENTILE == 99.5


def test_symmetric_auto_ignores_a_few_extreme_bins():
    image = _significance_image()
    limit = auto_half_width(image)
    # Five of 10 000 bins (0.05 %) are extreme: the limit is the background's, not 1000.
    assert 15.0 < limit < 21.0, limit
    assert np.isclose(limit, np.percentile(np.abs(image), AUTO_PERCENTILE, method="higher"))


def test_range_auto_takes_both_percentiles_and_ignores_extremes():
    rng = np.random.default_rng(1)
    values = rng.uniform(1.0, 3.0, size=20_000)  # log10 counts of the bulk
    values[:5] = 9.0  # five hot bins
    values[5:8] = -4.0
    lo, hi = auto_range(values)
    assert np.isclose(lo, np.percentile(values, 100.0 - AUTO_PERCENTILE, method="lower"))
    assert np.isclose(hi, np.percentile(values, AUTO_PERCENTILE, method="higher"))
    assert 1.0 <= lo < 1.1 and 2.9 < hi <= 3.0


def test_nan_and_infinite_bins_do_not_move_the_result():
    image = _significance_image(seed=2)
    holed = np.full((image.shape[0] * 2, image.shape[1]), np.nan)
    holed[::2] = image  # as many empty (NaN) bins as real ones
    holed[1, 0] = np.inf
    holed[3, 1] = -np.inf
    assert auto_half_width(holed) == auto_half_width(image)
    assert auto_range(holed) == auto_range(image)


def test_symmetric_auto_is_about_the_center():
    rng = np.random.default_rng(3)
    values = 5.0 + rng.uniform(-2.0, 2.0, size=10_000)
    values[:3] = 500.0
    limit = auto_half_width(values, center=5.0)
    assert np.isclose(limit, np.percentile(np.abs(values - 5.0), AUTO_PERCENTILE, method="higher"))
    assert 1.9 < limit < 2.0


@pytest.mark.parametrize("values", [np.array([]), np.full(6, np.nan), np.array([np.inf])])
def test_no_finite_data_gives_a_default_range(values):
    assert auto_half_width(values) == 1.0
    assert auto_range(values) == (0.0, 1.0)


def test_flat_data_gives_a_nonempty_range():
    assert auto_half_width(np.zeros(10)) == 1.0
    lo, hi = auto_range(np.full(10, 2.5))
    assert (lo, hi) == (2.5, 3.5)


def test_a_small_image_is_not_clipped():
    """With fewer than 200 bins (a co-evaporation matrix) the 99.5 % point is the extreme
    itself: the percentile only clips once at least 0.5 % of the bins lie beyond it."""
    values = np.linspace(-1.0, 1.0, 50)
    values[7] = 40.0
    assert auto_half_width(values) == 40.0
    assert auto_range(values) == (values.min(), 40.0)
