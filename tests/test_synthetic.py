"""Tests for the synthetic .epos generator (tests/synthetic.py)."""

import struct

import numpy as np
from synthetic import RECORD_SIZE, make_epos_file

MULTIPLICITIES = [3, 1, 2]
SEED = 0

# Big-endian record layout (44 bytes), defined independently of
# synthetic.py so the convention tests below read the file without relying
# on the generator's own dtype.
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

# Expected bytes of the first record, computed independently of
# synthetic.py's dtype/tofile path: replicate the exact
# np.random.default_rng(0) draw sequence used by make_epos_file for
# MULTIPLICITIES (9 uniform float32 fields in field order, then the pslep
# integer draw for event 0), take element 0 of each field, and pack with
# struct using the big-endian layout. ipp of the first record
# is MULTIPLICITIES[0] since it is the first ion of the first pulse.
EXPECTED_FIRST_RECORD = struct.pack(
    ">9f2I",
    13.696168899536133,  # x
    10.663578033447266,  # y
    171.48085021972656,  # z
    60.64266586303711,  # m_n
    3115.386962890625,  # tof
    7196.0205078125,  # v_dc
    971.6707153320312,  # v_pulse
    7.544002532958984,  # det_x
    -33.27877426147461,  # det_y
    671,  # pslep
    3,  # ipp
)


def test_file_size_matches_record_count(tmp_path):
    path = tmp_path / "synthetic.epos"
    n_ions = make_epos_file(path, MULTIPLICITIES, seed=SEED)

    assert n_ions == sum(MULTIPLICITIES)
    assert path.stat().st_size == RECORD_SIZE * n_ions


def test_first_record_bytes(tmp_path):
    path = tmp_path / "synthetic.epos"
    make_epos_file(path, MULTIPLICITIES, seed=SEED)

    with open(path, "rb") as f:
        first_record = f.read(RECORD_SIZE)

    assert len(EXPECTED_FIRST_RECORD) == RECORD_SIZE
    assert first_record == EXPECTED_FIRST_RECORD


def test_ipp_matches_input_multiplicities(tmp_path):
    multiplicities = [1, 1, 2, 3, 1, 2]
    path = tmp_path / "synthetic.epos"
    n_ions = make_epos_file(path, multiplicities, seed=SEED)
    assert n_ions == 10

    records = np.memmap(path, dtype=EPOS_DTYPE, mode="r")
    assert records.size == 10

    first = records["ipp"] > 0
    assert first.sum() == len(multiplicities)
    assert list(records["ipp"][first]) == multiplicities

    mult = np.repeat(records["ipp"][first], records["ipp"][first])
    assert list(mult) == [1, 1, 2, 2, 3, 3, 3, 1, 2, 2]
    del records


def test_non_first_ions_have_zero_ipp_and_pslep(tmp_path):
    multiplicities = [1, 1, 2, 3, 1, 2]
    path = tmp_path / "synthetic.epos"
    make_epos_file(path, multiplicities, seed=SEED)

    records = np.memmap(path, dtype=EPOS_DTYPE, mode="r")

    # Pulse-start positions derived from the input sequence alone, not from
    # the ipp/pslep fields under test, so this checks *where* the zeros are,
    # not just how many there are.
    pulse_start = np.cumsum([0] + multiplicities[:-1])
    is_pulse_start = np.zeros(sum(multiplicities), dtype=bool)
    is_pulse_start[pulse_start] = True

    assert np.all(records["ipp"][is_pulse_start] > 0)
    assert np.all(records["ipp"][~is_pulse_start] == 0)
    assert np.all(records["pslep"][~is_pulse_start] == 0)
    del records
