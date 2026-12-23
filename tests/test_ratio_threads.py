"""The other users of the error over events on threads (issue #91, point 5): `ratio_over_events`
(multiplicity statistics, the PME-vs-field profile, the PME volume's errors) and the composition's
three functions (the atom fractions of all elements in one pass). Bit for bit (`np.array_equal`,
NaN equal to NaN, dtypes) against their frozen code before #91 (`tests/frozen_field.py`), for 1, 2
and 8 threads, blocks of 1, 97, 1000 ions and the default, the groups kept or computed again.
"""

from __future__ import annotations

import dataclasses

import frozen_field as F
import numpy as np
import pytest

import lime_apt.analysis.composition as composition_module
import lime_apt.analysis.event_ratio as event_ratio_module
from lime_apt.analysis.composition import (
    atomic_composition,
    mean_fragment_size,
    molecular_ion_fraction,
)
from lime_apt.analysis.event_ratio import ratio_over_events
from lime_apt.core.events import EVENT_BLOCK

BLOCKS = (1, 97, 1000, EVENT_BLOCK)


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (np.isnan(a) and np.isnan(b))
    return a == b and type(a) is type(b)


def assert_same(new, old):
    for f in dataclasses.fields(old):
        assert _same(getattr(new, f.name), getattr(old, f.name)), f.name


def _data(seed=0, n_events=1200):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 5, size=n_events)
    sizes[[50, 600]] = 130  # larger than a block of 97
    event = np.repeat(np.arange(n_events, dtype=np.int64), sizes)
    n = event.size
    mult = np.repeat(sizes, sizes).astype(np.uint16)
    species = rng.integers(-2, 4, size=n)
    value = rng.normal(0.0, 1.0, size=n)
    return event, mult, species, value


@pytest.fixture
def setting(monkeypatch, request):
    block, n_threads, keep = request.param
    for module in (event_ratio_module, composition_module, F):
        monkeypatch.setattr(module, "EVENT_BLOCK", block)
    monkeypatch.setattr(event_ratio_module, "thread_count", lambda *args, **kwargs: n_threads)
    monkeypatch.setattr(event_ratio_module, "free_memory_bytes", lambda: (1 << 50) if keep else 0)
    return request.param


SETTINGS = [(b, t, keep) for b in BLOCKS for t in (1, 2, 8) for keep in (True, False)]


@pytest.mark.parametrize("setting", SETTINGS, indirect=True, ids=lambda s: f"block{s[0]}-{s[1]}threads-keep{s[2]}")
def test_ratio_over_events_on_threads_is_the_frozen_one(setting):
    event, mult, _, value = _data()
    edges = np.linspace(-2.0, 2.0, 41)
    bins = event_ratio_module.histogram_bin_index(value, edges)
    weights = np.abs(value)
    for args in (
        (event, mult > 1),
        (event, mult > 1, None, bins, 40),
        (event, weights, weights + 1.0, bins, 40),
        (event[::-1].copy(), mult > 1, None, bins, 40),  # not in order: one block
        (event[:0], mult[:0] > 1),
    ):
        assert_same(ratio_over_events(*args), F.ratio_over_events(*args))


@pytest.mark.parametrize("setting", SETTINGS, indirect=True, ids=lambda s: f"block{s[0]}-{s[1]}threads-keep{s[2]}")
def test_the_composition_on_threads_is_the_frozen_one(setting):
    event, _, species, _ = _data(seed=3)
    n_atoms = np.array([1, 2, 1, 3], dtype=np.int64)
    composition = [(("Al", 1),), (("Al", 1), ("O", 1)), (("Ni", 1),), (("Ni", 2), ("O", 1))]
    for ev, sp in ((event, species), (event[::-1].copy(), species), (event, np.full(event.size, -1))):
        assert_same(molecular_ion_fraction(sp, n_atoms, event=ev), F.molecular_ion_fraction(sp, n_atoms, event=ev))
        assert_same(mean_fragment_size(sp, n_atoms, event=ev), F.mean_fragment_size(sp, n_atoms, event=ev))
        assert_same(atomic_composition(sp, composition, event=ev), F.atomic_composition(sp, composition, event=ev))


def test_all_elements_of_the_atomic_composition_share_one_pass(monkeypatch):
    """Before #91 each element's error went over the ions twice; now every element's groups come
    from the same pass (one `_groups` call per element and block, none in a second pass when the
    groups are kept)."""
    event, _, species, _ = _data(seed=4)
    monkeypatch.setattr(composition_module, "EVENT_BLOCK", 500)
    monkeypatch.setattr(event_ratio_module, "free_memory_bytes", lambda: 1 << 50)
    calls = []
    real = composition_module._groups
    monkeypatch.setattr(composition_module, "_groups", lambda *a: calls.append(1) or real(*a))
    composition = [(("Al", 1),), (("Al", 1), ("O", 1)), (("Ni", 1),), (("Ni", 2), ("O", 1))]
    atomic_composition(species, composition, event=event)
    n_blocks = len(composition_module._blocks(species, event))
    assert len(calls) == 3 * n_blocks  # Al, Ni, O
