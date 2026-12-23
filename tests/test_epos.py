"""Tests for lime_apt.io.epos.read_epos, against tests/synthetic.py."""

import numpy as np
from synthetic import make_epos_file

from lime_apt.io.epos import DITHER_HALF_WIDTH_MM, read_epos

MULTIPLICITIES = [1, 1, 2, 3, 1, 2]
SEED = 0

# Big-endian record layout (44 bytes), defined independently of both
# synthetic.py and lime_apt.io.epos, used as an independent ground truth
# for what was actually written to the file.
EPOS_DTYPE = np.dtype(
    [
        ("x", ">f4"),
        ("y", ">f4"),
        ("z", ">f4"),
        ("m_n", ">f4"),
        ("tof", ">f4"),
        ("v_dc", ">f4"),
        ("v_pulse", ">f4"),
        ("det_x", ">f4"),
        ("det_y", ">f4"),
        ("pslep", ">u4"),
        ("ipp", ">u4"),
    ]
)

FIELDS = [
    "x",
    "y",
    "z",
    "m_n",
    "tof",
    "v_dc",
    "v_pulse",
    "det_x",
    "det_y",
    "pslep",
    "ipp",
]


def test_read_values_match_written(tmp_path):
    path = tmp_path / "synthetic.epos"
    make_epos_file(path, MULTIPLICITIES, seed=SEED)

    expected = np.memmap(path, dtype=EPOS_DTYPE, mode="r")
    data = read_epos(path)

    for field in FIELDS:
        assert np.array_equal(getattr(data, field), expected[field])


def test_multiplicity_and_event_index(tmp_path):
    path = tmp_path / "synthetic.epos"
    make_epos_file(path, MULTIPLICITIES, seed=SEED)

    data = read_epos(path)

    expected_mult = np.repeat(MULTIPLICITIES, MULTIPLICITIES)
    expected_event = np.repeat(np.arange(len(MULTIPLICITIES)), MULTIPLICITIES)

    assert data.mult.size == sum(MULTIPLICITIES)
    assert np.array_equal(data.mult, expected_mult)
    assert np.array_equal(data.event, expected_event)


def test_dither_false_leaves_detector_coordinates_unchanged(tmp_path):
    path = tmp_path / "synthetic.epos"
    make_epos_file(path, MULTIPLICITIES, seed=SEED)

    expected = np.memmap(path, dtype=EPOS_DTYPE, mode="r")
    data = read_epos(path, dither=False)

    assert np.array_equal(data.det_x, expected["det_x"])
    assert np.array_equal(data.det_y, expected["det_y"])


def test_dither_requires_seed(tmp_path):
    path = tmp_path / "synthetic.epos"
    make_epos_file(path, MULTIPLICITIES, seed=SEED)

    try:
        read_epos(path, dither=True)
    except ValueError:
        pass
    else:
        raise AssertionError("read_epos(dither=True) without a seed should raise")


def test_dither_is_deterministic_and_bounded(tmp_path):
    path = tmp_path / "synthetic.epos"
    make_epos_file(path, MULTIPLICITIES, seed=SEED)

    raw = np.memmap(path, dtype=EPOS_DTYPE, mode="r")
    first = read_epos(path, dither=True, seed=42)
    second = read_epos(path, dither=True, seed=42)

    assert np.array_equal(first.det_x, second.det_x)
    assert np.array_equal(first.det_y, second.det_y)

    assert not np.array_equal(first.det_x, raw["det_x"])
    assert not np.array_equal(first.det_y, raw["det_y"])

    assert np.all(np.abs(first.det_x - raw["det_x"]) <= DITHER_HALF_WIDTH_MM)
    assert np.all(np.abs(first.det_y - raw["det_y"]) <= DITHER_HALF_WIDTH_MM)

    different_seed = read_epos(path, dither=True, seed=43)
    assert not np.array_equal(first.det_x, different_seed.det_x)
