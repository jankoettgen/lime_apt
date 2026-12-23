"""The per-dataset result cache of the Saxey and pair correlation views (issue #46), in isolation.

Its use by the views -- computed once per setting, display identical after switching back, one
computation for a doubled request -- is tested in `tests/test_app.py`.
"""

from dataclasses import dataclass

import numpy as np

from lime_apt.app._result_cache import DEFAULT_LIMIT_BYTES, ResultCache, result_nbytes


@dataclass
class _Result:
    counts: np.ndarray
    edges: np.ndarray
    n_excluded: int = 0
    label: str = ""


def _result(n_bytes, seed=0):
    """A result of exactly `n_bytes` (one array), plus scalar fields that do not count."""
    return _Result(counts=np.full(n_bytes, seed, dtype=np.uint8), edges=np.empty(0), n_excluded=7, label="x")


class _Nested:
    """A result with its arrays in nested objects, which says how big it is itself."""

    def __init__(self, n_bytes):
        self.inner = [np.zeros(n_bytes, dtype=np.uint8)]

    def cache_nbytes(self):
        return sum(a.nbytes for a in self.inner)


def test_a_result_with_nested_arrays_gives_its_own_size_and_the_cache_evicts_by_it():
    assert result_nbytes(_Nested(300)) == 300
    cache = ResultCache(limit_bytes=1000)
    for key in "abcd":
        assert cache.put(key, _Nested(400))
    assert cache.keys() == ["c", "d"] and cache.nbytes == 800


def test_the_default_limit_is_one_gibibyte():
    assert DEFAULT_LIMIT_BYTES == 1 << 30
    assert ResultCache().limit_bytes == 1 << 30


def test_the_size_of_a_result_is_the_sum_of_nbytes_of_its_arrays():
    result = _Result(counts=np.zeros((10, 10), np.float32), edges=np.zeros(11), n_excluded=10**9, label="a" * 999)
    assert result_nbytes(result) == 400 + 88
    assert result_nbytes(_Result(counts=np.empty(0), edges=np.empty(0))) == 0


def test_get_returns_the_stored_result_and_none_for_an_unknown_key():
    cache = ResultCache()
    result = _result(80)
    assert cache.put(("saxey", "raw"), result) is True
    assert cache.get(("saxey", "raw")) is result
    assert cache.get(("saxey", "significance")) is None
    assert len(cache) == 1 and ("saxey", "raw") in cache and cache.nbytes == 80


def test_the_least_recently_used_entry_is_evicted_first():
    cache = ResultCache(limit_bytes=300)
    for name in "abc":
        assert cache.put(name, _result(100))
    assert cache.keys() == ["a", "b", "c"] and cache.nbytes == 300

    cache.get("a")  # a is now the most recently used, b the oldest
    assert cache.put("d", _result(100))
    assert cache.keys() == ["c", "a", "d"]
    assert cache.get("b") is None
    assert cache.nbytes == 300


def test_a_larger_entry_evicts_as_many_of_the_oldest_as_needed():
    cache = ResultCache(limit_bytes=300)
    for name in "abc":
        cache.put(name, _result(100))
    assert cache.put("big", _result(250))
    assert cache.keys() == ["big"] and cache.nbytes == 250


def test_a_result_over_the_limit_is_not_stored_and_evicts_nothing():
    cache = ResultCache(limit_bytes=300)
    cache.put("a", _result(100))
    assert cache.put("huge", _result(400)) is False
    assert "huge" not in cache
    assert cache.keys() == ["a"] and cache.nbytes == 100
    assert cache.put("exactly", _result(200)) is True  # up to the limit fits
    assert cache.nbytes == 300


def test_storing_a_key_again_replaces_it_and_keeps_the_size_right():
    cache = ResultCache(limit_bytes=1000)
    cache.put("a", _result(100))
    cache.put("b", _result(100))
    replacement = _result(300, seed=1)
    cache.put("a", replacement)
    assert cache.get("a") is replacement
    assert cache.keys() == ["b", "a"] and cache.nbytes == 400
    cache.put("a", _result(5000))  # too big now: the old entry under that key goes as well
    assert "a" not in cache and cache.nbytes == 100


def test_clear_empties_the_cache():
    cache = ResultCache()
    cache.put("a", _result(100))
    cache.clear()
    assert len(cache) == 0 and cache.nbytes == 0 and cache.get("a") is None
