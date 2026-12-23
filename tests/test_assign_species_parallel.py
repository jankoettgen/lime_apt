"""`assign_species` in blocks on threads (follow-up of issue #68): bit-identical to the one-thread loop
before it -- the frozen copy `_old_assign_species` below --, with 1, 2 and 8 threads and several
block sizes, for ions outside every range and exactly on range bounds, touching and overlapping
ranges (both `on_overlap` modes), big-endian float32 input (a memory-mapped .epos column) and
float64, the result's dtype included."""

import threading

import numpy as np
import pytest

from lime_apt.io import rrng
from lime_apt.io.rrng import _assign_species_with_overlaps, assign_species, read_rrng


def _old_assign_species(m_n, ranges, on_overlap="raise"):
    """`lime_apt.io.rrng.assign_species` as of commit 2fba5d0 (one thread, blocks in order)."""
    if on_overlap not in ("raise", "mark"):
        raise ValueError(f"on_overlap must be 'raise' or 'mark', got {on_overlap!r}")

    m_n = np.asarray(m_n)

    if ranges.overlaps:
        if on_overlap == "raise":
            raise ValueError("overlap")
        result = np.full(m_n.shape, -1, dtype=ranges.range_species.dtype)
        flat_m_n = m_n.reshape(-1)
        flat_result = result.reshape(-1)
        for start in range(0, flat_m_n.size, rrng._ASSIGN_BLOCK):
            block = flat_m_n[start : start + rrng._ASSIGN_BLOCK]
            flat_result[start : start + rrng._ASSIGN_BLOCK] = _assign_species_with_overlaps(block, ranges)
        return result

    lower = ranges.range_lower
    upper = ranges.range_upper
    species = ranges.range_species

    result = np.full(m_n.shape, -1, dtype=species.dtype)
    flat_m_n = m_n.reshape(-1)
    flat_result = result.reshape(-1)
    for start in range(0, flat_m_n.size, rrng._ASSIGN_BLOCK):
        block = flat_m_n[start : start + rrng._ASSIGN_BLOCK]
        idx = np.searchsorted(lower, block, side="right") - 1
        valid = idx >= 0
        idx_clipped = np.clip(idx, 0, lower.size - 1)
        in_range = valid & (block < upper[idx_clipped])
        flat_result[start : start + rrng._ASSIGN_BLOCK][in_range] = species[idx_clipped[in_range]]
    return result


# touching ranges (27.5 is the upper bound of Fe2 and the lower one of Fe3), a gap, ions below
# the first and above the last range
TOUCHING = """\
[Ions]
Number=3
Ion1=Fe
Ion2=O
Ion3=Sb
[Ranges]
Number=5
Range1=15.4000 15.6000 Vol:0.01 O:1 Color:FF0000
Range2=27.0000 27.5000 Vol:0.01 Fe:2 Color:00FFFF
Range3=27.5000 28.0000 Vol:0.01 Fe:3 Color:00FFFF
Range4=54.0000 55.0000 Vol:0.01 Fe:1 Color:00FFFF
Range5=60.5000 61.5000 Vol:0.01 Sb:1 Color:0000FF
"""

# overlapping ranges: two of one species (one species, not ambiguous) and two of different ones
OVERLAPPING = """\
[Ions]
Number=2
Ion1=Fe
Ion2=O
[Ranges]
Number=4
Range1=15.0000 16.0000 Vol:0.01 O:1 Color:FF0000
Range2=15.5000 16.5000 Vol:0.01 O:1 Color:FF0000
Range3=27.0000 28.0000 Vol:0.01 Fe:1 Color:00FFFF
Range4=27.5000 29.0000 Vol:0.01 O:2 Color:00FF00
"""


def _ranges(tmp_path, text, name):
    path = tmp_path / f"{name}.rrng"
    path.write_text(text)
    return read_rrng(path)


def _masses(ranges, n, dtype):
    """Uniform masses over 0-100 Da plus every range bound exactly, and just below and above it
    (in the input's own precision), shuffled."""
    rng = np.random.default_rng(1)
    bounds = np.concatenate([ranges.range_lower, ranges.range_upper]).astype(dtype)
    near = np.concatenate([bounds, np.nextafter(bounds, -np.inf), np.nextafter(bounds, np.inf)])
    m_n = np.concatenate([rng.uniform(0.0, 100.0, n).astype(dtype), np.repeat(near, 5)])
    return m_n[rng.permutation(m_n.size)]


@pytest.mark.parametrize("n_threads", [1, 2, 8])
@pytest.mark.parametrize("block", [1, 7, 1000, 1 << 22])
@pytest.mark.parametrize("dtype", [">f4", "<f8"])
@pytest.mark.parametrize("case", ["touching", "overlapping"])
def test_bit_identical_to_the_one_thread_loop(tmp_path, monkeypatch, n_threads, block, dtype, case):
    ranges = _ranges(tmp_path, TOUCHING if case == "touching" else OVERLAPPING, case)
    monkeypatch.setattr(rrng, "_ASSIGN_BLOCK", block)
    m_n = _masses(ranges, 2000 if block == 1 else 50_000, dtype)
    on_overlap = "mark" if case == "overlapping" else "raise"
    expected = _old_assign_species(m_n, ranges, on_overlap)
    result = assign_species(m_n, ranges, on_overlap, n_threads=n_threads)
    assert result.dtype == expected.dtype
    assert np.array_equal(result, expected)
    assert (result == -1).any() and (result >= 0).any()  # outside every range, and inside one
    if case == "overlapping":
        assert (result == -2).any()


def test_threads_chosen_by_default_and_other_shapes(tmp_path, monkeypatch):
    ranges = _ranges(tmp_path, TOUCHING, "touching")
    monkeypatch.setattr(rrng, "_ASSIGN_BLOCK", 997)
    m_n = _masses(ranges, 30_000, ">f4")
    assert np.array_equal(assign_species(m_n, ranges), _old_assign_species(m_n, ranges))
    square = m_n[: (m_n.size // 10) * 10].reshape(-1, 10)
    assert np.array_equal(assign_species(square, ranges, n_threads=4), _old_assign_species(square, ranges))
    empty = m_n[:0]
    result = assign_species(empty, ranges, n_threads=8)
    assert result.shape == (0,) and result.dtype == _old_assign_species(empty, ranges).dtype


def test_overlaps_still_raise_by_default(tmp_path):
    ranges = _ranges(tmp_path, OVERLAPPING, "overlapping")
    with pytest.raises(ValueError, match="Overlapping"):
        assign_species(np.array([15.7]), ranges, n_threads=4)


@pytest.mark.parametrize("n_threads", [1, 4])
def test_cancel_is_checked_before_every_block(tmp_path, monkeypatch, n_threads):
    from lime_apt.core.pairs import Cancelled

    ranges = _ranges(tmp_path, TOUCHING, "touching")
    monkeypatch.setattr(rrng, "_ASSIGN_BLOCK", 100)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        assign_species(_masses(ranges, 10_000, ">f4"), ranges, n_threads=n_threads, cancel=cancel)
