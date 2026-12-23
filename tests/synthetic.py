"""Synthetic .epos file generator for tests.

Builds a valid, deterministic .epos file from a given per-event multiplicity
sequence, following the record layout and the ipp/pslep convention of the
multiplicity convention: ipp and pslep are set only on the first ion of each pulse and
are zero on every subsequent ion of that same pulse.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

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

RECORD_SIZE = EPOS_DTYPE.itemsize  # 44


def make_epos_file(path: str | Path, multiplicities, seed: int) -> int:
    """Write a synthetic .epos file for the given per-event multiplicity sequence.

    `multiplicities` is a sequence of positive integers, one per pulse/event,
    giving the number of ions recorded for that pulse. All non-structural
    fields (position, mass-to-charge, time-of-flight, voltages, detector
    coordinates, pulse gap) are drawn from `numpy.random.default_rng(seed)`,
    in field order, so the output is fully determined by `multiplicities` and
    `seed`.

    Returns the total number of ion records written.
    """
    multiplicities = np.asarray(multiplicities, dtype=np.uint32)
    if multiplicities.size == 0 or np.any(multiplicities < 1):
        raise ValueError(
            "multiplicities must be a non-empty sequence of positive integers"
        )

    n_ions = int(multiplicities.sum())
    n_events = multiplicities.size
    rng = np.random.default_rng(seed)

    records = np.zeros(n_ions, dtype=EPOS_DTYPE)
    records["x"] = rng.uniform(-50.0, 50.0, n_ions)
    records["y"] = rng.uniform(-50.0, 50.0, n_ions)
    records["z"] = rng.uniform(0.0, 200.0, n_ions)
    records["m_n"] = rng.uniform(1.0, 200.0, n_ions)
    records["tof"] = rng.uniform(100.0, 5000.0, n_ions)
    records["v_dc"] = rng.uniform(1000.0, 10000.0, n_ions)
    records["v_pulse"] = rng.uniform(0.0, 2000.0, n_ions)
    records["det_x"] = rng.uniform(-40.0, 40.0, n_ions)
    records["det_y"] = rng.uniform(-40.0, 40.0, n_ions)

    first_index = np.concatenate(
        ([0], np.cumsum(multiplicities)[:-1])
    ).astype(np.int64)
    records["pslep"][first_index] = rng.integers(
        1, 1000, size=n_events, dtype=np.uint32
    )
    records["ipp"][first_index] = multiplicities

    records.tofile(Path(path))
    return n_ions
