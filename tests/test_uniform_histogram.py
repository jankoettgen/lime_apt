"""The NumPy fallback for `fast_histogram.histogram2d` (issue #97, `core/uniform_histogram.py`).

`analysis.correlation` uses `fast_histogram`; when it cannot be imported (Smart App Control blocks
its compiled `_histogram_core` now and then) the NumPy version takes its place. It must give the
same counts bit for bit -- on values exactly on bin edges, one ULP beside them, at the range
limits, NaN and infinities -- and an import error must lead to the fallback,
with one warning, not to a failed start.
"""

from __future__ import annotations

import itertools
import subprocess
import sys

import numpy as np
import pytest
from fast_histogram_helpers import import_fast_histogram

from lime_apt.core.uniform_histogram import CHUNK, histogram2d

fast_histogram = import_fast_histogram(module_level=True)  # skips where Smart App Control blocks it


_BINS = [(1, 1), (7, 3), (10, 10), (1000, 1000), (200, 37)]
_RANGES = [((0.0, 500.0), (0.0, 500.0)), ((-3.3, 7.1), (0.1, 0.7)), ((1e-3, 1e-3 + 1e-6), (12.0, 13.0))]


def _assert_same(x, y, bins, range_):
    expected = fast_histogram.histogram2d(x, y, bins=bins, range=range_)
    got = histogram2d(x, y, bins=bins, range=range_)
    assert got.dtype == expected.dtype == np.float64
    assert got.shape == expected.shape
    np.testing.assert_array_equal(got, expected)


def _edge_values(lo, hi, n, dtype):
    """Every bin edge in `dtype`, and the next value below and above each."""
    edges = np.linspace(lo, hi, n + 1).astype(dtype)
    down = np.nextafter(edges, dtype(-np.inf))
    up = np.nextafter(edges, dtype(np.inf))
    return np.concatenate([edges, down, up])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("bins", "ranges"), list(itertools.product(_BINS, _RANGES)))
def test_every_pair_of_edge_values_lands_where_fast_histogram_puts_it(bins, ranges, dtype):
    (nx, ny), (xr, yr) = bins, ranges
    special = np.array([np.nan, np.inf, -np.inf, 1e30, -1e30, *xr, *yr], dtype=dtype)
    gx, gy = np.meshgrid(
        np.concatenate([_edge_values(*xr, nx, dtype), special]),
        np.concatenate([_edge_values(*yr, ny, dtype), special]),
    )
    _assert_same(gx.ravel(), gy.ravel(), (nx, ny), [xr, yr])
    # big-endian, as in a memory-mapped .epos column
    _assert_same(gx.ravel().astype(gx.dtype.newbyteorder(">")), gy.ravel(), (nx, ny), [xr, yr])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ranges", _RANGES)
def test_random_values_in_and_around_the_range_match(ranges, dtype):
    rng = np.random.default_rng(1)
    (xr, yr) = ranges
    x = rng.uniform(xr[0] - (xr[1] - xr[0]), xr[1] + (xr[1] - xr[0]), 50_000).astype(dtype)
    y = rng.uniform(yr[0] - (yr[1] - yr[0]), yr[1] + (yr[1] - yr[0]), 50_000).astype(dtype)
    _assert_same(x, y, (200, 37), [xr, yr])
    _assert_same(x, y, 64, [xr, yr])  # one int for both axes


def test_more_points_than_one_chunk_integers_and_empty_input_match():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 10, 2 * CHUNK + 17)
    _assert_same(x, x[::-1].copy(), 100, [[0, 10], [0, 10]])
    k = rng.integers(0, 50, 100_000).astype(np.uint32)
    _assert_same(k, k[::-1].copy(), 49, [[0, 49], [0, 49]])
    _assert_same(np.zeros(0, np.float32), np.zeros(0, np.float32), 5, [[0, 1], [0, 1]])


def test_invalid_arguments_are_rejected():
    x = np.zeros(3)
    for bins, range_ in [(0, [[0, 1], [0, 1]]), (5, [[1, 1], [0, 1]]), (5, [[0, np.inf], [0, 1]])]:
        with pytest.raises(ValueError):
            histogram2d(x, x, bins, range_)
    with pytest.raises(ValueError):
        histogram2d(x, np.zeros(4), 5, [[0, 1], [0, 1]])


# In a child: make fast_histogram's compiled module fail to load as Smart App Control does, then
# import the analysis and use it twice; print which histogram it took.
_CHILD = r"""
import importlib.abc
import logging
import sys

import numpy as np

logging.basicConfig(level=logging.WARNING, stream=sys.stdout, format="LOG|%(levelname)s|%(name)s|%(message)s")


class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "fast_histogram._histogram_core":
            raise ImportError(
                "DLL load failed while importing _histogram_core: "
                "An Application Control policy has blocked this file.",
                name=fullname,
                path=r"C:\x\_histogram_core.pyd",
            )
        return None


sys.meta_path.insert(0, Refuse())
from lime_apt.analysis import correlation
import lime_apt.analysis.correlation  # a second import: no second warning

print("MODULE|" + correlation.histogram2d.__module__)
m_n = np.array([1.0, 2.0, 3.0, 2.0], dtype=np.float32)
result = correlation.saxey_histogram(m_n, np.array([0, 2]), np.array([1, 3]), bin_width=1.0, mass_range=(0, 4))
print("TOTAL|" + str(int(result.counts.sum())))
"""


def test_an_import_error_of_fast_histogram_falls_back_to_numpy_with_one_warning():
    completed = subprocess.run(
        [sys.executable, "-c", _CHILD], capture_output=True, text=True, timeout=120, check=False
    )
    detail = f"exit {completed.returncode}\n{completed.stdout}\n--- stderr ---\n{completed.stderr}"
    assert completed.returncode == 0, detail
    lines = completed.stdout.splitlines()
    assert "MODULE|lime_apt.core.uniform_histogram" in lines, detail
    assert "TOTAL|4" in lines, detail  # two pairs, both orientations
    warnings = [line for line in lines if line.startswith("LOG|WARNING|lime_apt.analysis.correlation|")]
    assert len(warnings) == 1, detail
    assert "fast_histogram could not be imported" in warnings[0], detail
    assert "Application Control policy" in warnings[0], detail


def test_without_an_import_error_fast_histogram_is_used():
    from lime_apt.analysis import correlation

    assert correlation.histogram2d is fast_histogram.histogram2d
