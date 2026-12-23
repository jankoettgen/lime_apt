"""Reader for reconstructed .epos files.

Records are 44 bytes, big-endian (see `EPOS_DTYPE`). `ipp` and `pslep` are recorded only on the
first ion of a pulse (0 on every further ion); see "Code conventions" in CONTRIBUTING.md for the
multiplicity convention this module relies on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lime_apt.core.events import (
    IonsPerPulseError,
    _mult_dtype,  # noqa: F401 - the type rule of `mult`, kept importable here
    _multiplicity_of_pulses,
    first_ion_counts,
)
from lime_apt.core.number_format import format_number
from lime_apt.core.threads import register_mapping

EPOS_DTYPE = np.dtype(
    [
        ("x", ">f4"),  # nm, reconstruction
        ("y", ">f4"),  # nm
        ("z", ">f4"),  # nm
        ("m_n", ">f4"),  # Da, mass-to-charge
        ("tof", ">f4"),  # ns
        ("v_dc", ">f4"),  # V
        ("v_pulse", ">f4"),  # V
        ("det_x", ">f4"),  # mm, detector
        ("det_y", ">f4"),  # mm
        ("pslep", ">u4"),  # pulses since last event pulse
        ("ipp", ">u4"),  # ions per pulse
    ]
)

RECORD_SIZE = EPOS_DTYPE.itemsize  # 44

DITHER_HALF_WIDTH_MM = 0.025


class EposFormatError(ValueError):
    """An .epos file `read_epos` cannot use. `str(exc)` is a complete, user-readable message."""


def _no_multi_hit_message(pslep_missing: bool) -> str:
    fields = "ions-per-pulse and pulses-since-last-event fields" if pslep_missing else "ions-per-pulse field"
    verb = "are" if pslep_missing else "is"
    return (
        "No multi-hit information in this file. "
        f"The {fields} of this .epos file {verb} empty, so detector events cannot be "
        "reconstructed and multi-hit analysis is not possible. "
        "Export the reconstruction again with multi-hit information included."
    )


def _inconsistent_message(announced: int, records: int) -> str:
    return (
        "Inconsistent or truncated .epos file. "
        f"The ions-per-pulse values announce {format_number(announced, grouped=True)} ions, but the file holds "
        f"{format_number(records, grouped=True)} records. The file may be cut off or damaged; "
        "export the reconstruction again."
    )


def _structure_message(position: int) -> str:
    cause = (
        "the file does not start with the first record of a pulse"
        if position == 0
        else "the value before it disagrees with the number of records of its pulse"
    )
    return (
        "Inconsistent .epos file. "
        "The ions-per-pulse values add up to the number of records, but do not describe whole pulses: "
        f"record {format_number(position + 1, grouped=True)}, where a pulse should start, holds no ions-per-pulse "
        f"value ({cause}). The file may be damaged or was edited; export the reconstruction again."
    )


def _event_dtype(n_events: int) -> type:
    """The type of the event index (0 .. `n_events` - 1): int32 below 2**31 events, so that even the
    largest index plus one (a `minlength`, a count of events) still fits; else int64."""
    return np.int32 if n_events < np.iinfo(np.int32).max else np.int64


@dataclass
class EposData:
    """Per-ion arrays read from an .epos file.

    `pslep` and `ipp` follow the raw file convention: both are nonzero only
    on the first ion of a pulse and zero on every subsequent ion of that
    pulse. `mult` and `event` are per-ion and derived from `ipp`: `event` is
    int32 (int64 from 2**31 - 1 events on), `mult` uint8 (uint16 for an event of
    more than 255 ions, the type of `ipp` beyond 65535), whichever the values
    of the file fit -- 5 bytes per ion instead of 12 (follow-up of issue #68).
    """

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    m_n: np.ndarray
    tof: np.ndarray
    v_dc: np.ndarray
    v_pulse: np.ndarray
    det_x: np.ndarray
    det_y: np.ndarray
    pslep: np.ndarray
    ipp: np.ndarray
    mult: np.ndarray
    event: np.ndarray


def read_epos(
    path: str | Path, dither: bool = False, seed: int | None = None
) -> EposData:
    """Read an .epos file, memory-mapped, and derive per-ion multiplicity and event index.

    If `dither` is True, uniform noise of +/-0.025 mm is added to `det_x` and
    `det_y`; `seed` is then required, and the result is reproducible for a
    given seed. With `dither=False` (default), `det_x` and `det_y` are
    returned unchanged.
    """
    if dither and seed is None:
        raise ValueError("seed is required when dither=True")

    path = Path(path)
    size = path.stat().st_size
    if size == 0:
        raise EposFormatError("This .epos file contains no records.")
    if size % RECORD_SIZE:
        raise EposFormatError(
            f"The size of this file ({format_number(size, grouped=True)} bytes) is not a multiple of the {RECORD_SIZE}-byte "
            "record size of an .epos file. The file is cut off or damaged, or is not an .epos file."
        )
    raw = np.memmap(path, dtype=EPOS_DTYPE, mode="r")
    register_mapping(raw)  # its resident pages cover the threads' memory reserve (core.threads)

    # The one check of the ions-per-pulse values (`lime_apt.core.events.first_ion_counts`, also behind
    # `multiplicity_from_ions_per_pulse`): before np.repeat, which would allocate `announced` entries.
    try:
        ipp = first_ion_counts(raw["ipp"])
    except IonsPerPulseError as exc:
        if exc.kind == "no_first_ion":
            raise EposFormatError(_no_multi_hit_message(pslep_missing=not raw["pslep"].any())) from None
        if exc.kind == "announced":
            raise EposFormatError(_inconsistent_message(exc.announced, raw.size)) from None
        raise EposFormatError(_structure_message(exc.position)) from None
    mult = _multiplicity_of_pulses(ipp)
    event = np.repeat(np.arange(ipp.size, dtype=_event_dtype(ipp.size)), ipp)

    assert mult.size == raw.size  # guaranteed by the check above

    det_x = raw["det_x"]
    det_y = raw["det_y"]
    if dither:
        rng = np.random.default_rng(seed)
        det_x = (
            det_x + rng.uniform(-DITHER_HALF_WIDTH_MM, DITHER_HALF_WIDTH_MM, det_x.size)
        ).astype(np.float32)
        det_y = (
            det_y + rng.uniform(-DITHER_HALF_WIDTH_MM, DITHER_HALF_WIDTH_MM, det_y.size)
        ).astype(np.float32)

    return EposData(
        x=raw["x"],
        y=raw["y"],
        z=raw["z"],
        m_n=raw["m_n"],
        tof=raw["tof"],
        v_dc=raw["v_dc"],
        v_pulse=raw["v_pulse"],
        det_x=det_x,
        det_y=det_y,
        pslep=raw["pslep"],
        ipp=raw["ipp"],
        mult=mult,
        event=event,
    )
