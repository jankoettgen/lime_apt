"""The 3D PME kernel: local PME on a voxel grid, without the GUI (issue #147).

One entry point, `compute_pme3d`, for the computation behind the 3D PME volume of the "3D volume"
tab, so that it can run outside LIME (from Python in another program) with the same results. It is
a thin layer over `lime_apt.analysis.multiplicity` (`multiplicity_counts`,
`multiplicity_volume_from_counts`), the one implementation the tab and the Interface tab count
with: no computation of its own, only plain arrays in, checked, and a result that records what
it was computed with.

Dependencies: NumPy and the standard library (SciPy is not imported by the kernel). Nothing of Qt,
pyqtgraph or OpenGL, nothing of `lime_apt.app` or `lime_apt.viz`; written for Python 3.10 and
later, as is everything it imports from `lime_apt` (`tests/test_pme3d.py` checks both).

Conventions:

- Multiplicity: per ion, the number of ions of the event (pulse) it belongs to, the same value
  (>= 1) on every ion of the event -- LIME's convention, as `lime_apt.io.epos.read_epos` gives
  `mult`. Files store it otherwise: `multiplicity_from_ions_per_pulse` converts the first-ion
  convention of .epos files and CAMECA's software (only the first ion of a pulse carries the
  count, the others 0), `multiplicity_from_pulses` pulse numbers (pulse, pulse delta). Both belong
  on the whole dataset, before a subset is taken.
- Ion types: `ion_type` per ion, uint8, an index into the ion list (0 ... 253), `AMBIGUOUS` (254)
  for an ion in the ranges of several ions, `UNRANGED` (255) for an ion in no range.
  `ion_type_from_species_index` converts LIME's species index (-2 ambiguous, -1 unranged).
- Selection: `species_mask`, a bool array of 256 entries indexed by `ion_type`, selects the ions
  whose type is True; None selects every ion.

The PME counts the ions as detected: it is not corrected for the detection efficiency of the
instrument, and the multiplicity seen depends on it (an event loses ions with the efficiency), so
local PMEs of instruments with different efficiencies are not comparable as they are.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from lime_apt.analysis.multiplicity import (
    MultiplicityCounts,
    MultiplicityVolume,
    multiplicity_counts,
    multiplicity_volume_from_counts,
)
from lime_apt.core.events import (
    IonsPerPulseError,
    multiplicity_from_ions_per_pulse,
    multiplicity_from_pulses,
)

__all__ = [
    "AMBIGUOUS",
    "DEFAULT_MIN_OCCUPANCY",
    "DEFAULT_VOXEL_SIZE",
    "ION_TYPE_VALUES",
    "MAX_ION_TYPES",
    "PME3D_KERNEL_VERSION",
    "UNRANGED",
    "IonsPerPulseError",
    "Pme3dParams",
    "Pme3dResult",
    "compute_pme3d",
    "ion_type_from_species_index",
    "multiplicity_from_ions_per_pulse",
    "multiplicity_from_pulses",
    "pme3d_from_counts",
    "positions_from_columns",
    "species_mask_from_indices",
]

# Raised whenever a change would give another result for the same input.
PME3D_KERNEL_VERSION = 1

# The defaults of the 3D PME tab ("Voxel size", "Minimum occupancy").
DEFAULT_VOXEL_SIZE = 1.0  # nm
DEFAULT_MIN_OCCUPANCY = 3  # ions

UNRANGED = 255
AMBIGUOUS = 254
MAX_ION_TYPES = 254  # ion types 0 ... 253
ION_TYPE_VALUES = 256  # the length of a species mask


def _is_number(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


@dataclass(frozen=True)
class Pme3dParams:
    """The parameters of the 3D PME, named and preset as in the 3D PME tab.

    `voxel_size`: edge length of the cubic voxels, nm (> 0). `min_occupancy`: the ions (of the
    selection) a voxel needs for a PME; a voxel with fewer is not valid (its PME NaN). The tab's
    "Ions" selection is `compute_pme3d`'s `species_mask`. Raises `ValueError` for a value out of
    range; the values are kept as given (the grid is computed with `voxel_size` as passed).
    """

    voxel_size: float = DEFAULT_VOXEL_SIZE
    min_occupancy: int = DEFAULT_MIN_OCCUPANCY

    def __post_init__(self) -> None:
        if not _is_number(self.voxel_size) or not math.isfinite(self.voxel_size) or self.voxel_size <= 0:
            raise ValueError(f"voxel_size must be a finite number of nm above 0, got {self.voxel_size!r}")
        if not isinstance(self.min_occupancy, (int, np.integer)) or isinstance(self.min_occupancy, (bool, np.bool_)):
            raise ValueError(f"min_occupancy must be a whole number of ions, got {self.min_occupancy!r}")  # noqa: TRY004 - ValueError for any invalid input (#147)
        if self.min_occupancy < 1:
            raise ValueError(f"min_occupancy must be at least 1, got {self.min_occupancy!r}")


@dataclass(frozen=True, eq=False)
class Pme3dResult:
    """The local PME on a voxel grid, with what it was computed from.

    Grid: `x_edges`, `y_edges`, `z_edges` (nm), the voxel boundaries along each axis, cubes of
    `params.voxel_size` from the smallest coordinate of all ions (selected or not) up to past the
    largest; `origin` is the corner of the first voxel, `shape` the number of voxels per axis
    (x, y, z), and voxel `[i, j, k]` spans `x_edges[i:i + 2]` and so on. The edges are the exact
    boundaries the ions were binned by (`origin + index * voxel_size`, computed in float64).

    Per voxel, arrays of `shape`: `ion_counts`, the ions (of the selection) in it; `multi_counts`,
    those of them in multiple events (multiplicity > 1); both float64 holding whole numbers.
    `pme = multi_counts / ion_counts` where `valid`, NaN elsewhere; `valid` is
    `ion_counts >= params.min_occupancy`. A multiple event whose ions lie in several voxels counts
    in each with the ions it has there.

    `params` and `species_mask` (a read-only copy, or None for all ions) are those used,
    `kernel_version` is `PME3D_KERNEL_VERSION` at the time.
    """

    x_edges: np.ndarray
    y_edges: np.ndarray
    z_edges: np.ndarray
    ion_counts: np.ndarray
    multi_counts: np.ndarray
    pme: np.ndarray
    valid: np.ndarray
    params: Pme3dParams
    species_mask: np.ndarray | None = None
    kernel_version: int = PME3D_KERNEL_VERSION

    @property
    def origin(self) -> tuple[float, float, float]:
        return (float(self.x_edges[0]), float(self.y_edges[0]), float(self.z_edges[0]))

    @property
    def voxel_size(self) -> float:
        return self.params.voxel_size

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(n) for n in self.pme.shape)

    def counts(self) -> MultiplicityCounts:
        """The voxel counts (the same arrays, no copy), for `pme3d_from_counts` with another
        minimum occupancy."""
        return MultiplicityCounts(self.x_edges, self.y_edges, self.z_edges, self.ion_counts, self.multi_counts)

    def volume(self) -> MultiplicityVolume:
        """The same result as LIME's `MultiplicityVolume` (the same arrays, no copy; no error per
        voxel), as `multiplicity_volume_from_counts` gives it."""
        return MultiplicityVolume(
            x_edges=self.x_edges,
            y_edges=self.y_edges,
            z_edges=self.z_edges,
            pme_volume=self.pme,
            count_volume=self.ion_counts,
        )


def _checked_mask(species_mask) -> np.ndarray | None:
    if species_mask is None:
        return None
    mask = np.asarray(species_mask)
    if mask.dtype != np.bool_ or mask.shape != (ION_TYPE_VALUES,):
        raise ValueError(
            f"species_mask must be a bool array of {ION_TYPE_VALUES} entries (one per ion type value, "
            f"{AMBIGUOUS} ambiguous, {UNRANGED} unranged) or None, got {mask.dtype} of shape {mask.shape}"
        )
    mask = mask.copy()
    mask.flags.writeable = False
    return mask


def compute_pme3d(
    positions: np.ndarray,
    multiplicity: np.ndarray,
    ion_type: np.ndarray | None,
    species_mask: np.ndarray | None,
    params: Pme3dParams,
    *,
    n_threads: int | None = None,
    cancel=None,
) -> Pme3dResult:
    """The local PME of every voxel: of the ions in it (or of the selected ones), the fraction in
    multiple events (multiplicity > 1), each ion keeping the multiplicity of its whole event.

    `positions` (N, 3): the reconstructed x, y, z of every ion, nm. float32 or float64, either
    byte order (as stored in an .epos file, big-endian), any strides: a contiguous array, or a
    view into records (`positions_from_columns`) -- the same numbers give the same result
    bit for bit. Nothing is converted or copied: the columns are read as views, in blocks, in the
    dtype given, which also sets the precision of the grid's extremes, so float32 and float64 of
    the same coordinates can give grids that differ in the last bits.

    `multiplicity` (N,): integers (any type), per ion the number of ions of its event, the same on
    every ion of it (LIME's convention, see the module docstring). A 0 means the first-ion
    convention of the files and raises `ValueError`; convert with
    `multiplicity_from_ions_per_pulse`. Only `multiplicity > 1` enters the PME.

    `ion_type` (N,) uint8 and `species_mask` (256,) bool: the ions counted are those with
    `species_mask[ion_type]` True (see the module docstring); `species_mask` None counts every ion
    and then `ion_type` may be None. The grid is that of all ions either way, so the voxels of
    every selection coincide; a selection without ions gives `ion_counts` of zeros and a PME of NaN.

    `params`: `Pme3dParams`. `n_threads` (None: chosen from the free memory) and `cancel` (a
    `threading.Event`, checked before every block of ions; once set, the counting stops with
    `lime_apt.core.pairs.Cancelled`) do not change the result.

    Raises `ValueError` for input of the wrong shape or type, and for an empty `positions`.
    Memory: the count arrays (8 bytes per voxel each, per thread while counting) and block-sized
    temporaries, about 64 bytes per ion of a block of 4 million ions per thread.
    """
    if not isinstance(params, Pme3dParams):
        raise ValueError(f"params must be a Pme3dParams, got {type(params).__name__}")  # noqa: TRY004 - ValueError for any invalid input (#147)
    positions = np.asarray(positions)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must have the shape (N, 3), got {positions.shape}")
    if positions.dtype.kind != "f" or positions.dtype.itemsize not in (4, 8):
        raise ValueError(f"positions must be float32 or float64, got {positions.dtype}")
    n = positions.shape[0]
    if n == 0:
        raise ValueError("positions holds no ion")
    multiplicity = np.asarray(multiplicity)
    if multiplicity.shape != (n,):
        raise ValueError(f"multiplicity must have the shape ({n},), one value per ion, got {multiplicity.shape}")
    if multiplicity.dtype.kind not in "iu":
        raise ValueError(f"multiplicity must be integers, got {multiplicity.dtype}")
    if multiplicity.min() < 1:
        raise ValueError(
            "multiplicity holds a value below 1: it must give every ion the size of its event (>= 1). "
            "A 0 on every ion but the first of a pulse is the first-ion convention of the files; "
            "convert it with multiplicity_from_ions_per_pulse."
        )
    mask = _checked_mask(species_mask)
    if ion_type is not None:
        ion_type = np.asarray(ion_type)
        if ion_type.dtype != np.uint8 or ion_type.shape != (n,):
            raise ValueError(
                f"ion_type must be a uint8 array of shape ({n},), one value per ion, got {ion_type.dtype} "
                f"of shape {ion_type.shape}"
            )
    elif mask is not None:
        raise ValueError("species_mask needs ion_type, the ion type of every ion")

    x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]
    if mask is None:
        counts = multiplicity_counts(x, y, z, multiplicity, params.voxel_size, n_threads=n_threads, cancel=cancel)
    else:
        counts = multiplicity_counts(
            x, y, z, multiplicity, params.voxel_size,
            species_index=ion_type, species=np.flatnonzero(mask), n_threads=n_threads, cancel=cancel,
        )  # fmt: skip
    return _result(counts, params, mask)


def pme3d_from_counts(
    counts: MultiplicityCounts, params: Pme3dParams, species_mask: np.ndarray | None = None
) -> Pme3dResult:
    """`compute_pme3d`'s result from the voxel counts of an earlier one (`Pme3dResult.counts`)
    for another minimum occupancy, without counting the ions again: bit for bit what
    `compute_pme3d` gives for `params`. `params.voxel_size` must be that of the counts' grid
    (`ValueError` otherwise); `species_mask` is only recorded in the result."""
    if not isinstance(params, Pme3dParams):
        raise ValueError(f"params must be a Pme3dParams, got {type(params).__name__}")  # noqa: TRY004 - ValueError for any invalid input (#147)
    for edges in (counts.x_edges, counts.y_edges, counts.z_edges):
        if edges.size >= 2 and not math.isclose(float(edges[1] - edges[0]), float(params.voxel_size), rel_tol=1e-6):
            raise ValueError(
                f"params.voxel_size {params.voxel_size!r} is not the voxel size of the counts' grid "
                f"({float(edges[1] - edges[0])!r})"
            )
    return _result(counts, params, _checked_mask(species_mask))


def _result(counts: MultiplicityCounts, params: Pme3dParams, mask: np.ndarray | None) -> Pme3dResult:
    volume = multiplicity_volume_from_counts(counts, params.min_occupancy)
    return Pme3dResult(
        x_edges=counts.x_edges,
        y_edges=counts.y_edges,
        z_edges=counts.z_edges,
        ion_counts=counts.count_volume,
        multi_counts=counts.multi_volume,
        pme=volume.pme_volume,
        valid=counts.count_volume >= params.min_occupancy,
        params=params,
        species_mask=mask,
    )


def ion_type_from_species_index(species_index: np.ndarray, n_species: int) -> np.ndarray:
    """`ion_type` (uint8) from LIME's species index per ion (`lime_apt.io.rrng.assign_species`
    with `on_overlap="mark"`): a species 0 ... `n_species` - 1 keeps its index, -1 (unranged)
    becomes `UNRANGED`, -2 (ambiguous) `AMBIGUOUS`. `ValueError` for more than `MAX_ION_TYPES`
    species (they do not fit beside the two codes) and for an index out of range. One uint8 array
    over all ions."""
    if n_species > MAX_ION_TYPES:
        raise ValueError(
            f"the ion list has {n_species} ions; ion_type (uint8) holds at most {MAX_ION_TYPES} "
            f"beside the codes {AMBIGUOUS} (ambiguous) and {UNRANGED} (unranged)"
        )
    species_index = np.asarray(species_index)
    if species_index.ndim != 1 or species_index.dtype.kind not in "iu":
        raise ValueError(f"species_index must be a 1-D integer array, got {species_index.dtype} of shape {species_index.shape}")
    if species_index.size and (species_index.min() < -2 or species_index.max() >= n_species):
        raise ValueError(f"species_index holds a value outside -2 ... {n_species - 1}")
    # -1 and -2 wrap to 255 and 254 in uint8 (two's complement), the codes of UNRANGED and AMBIGUOUS.
    return species_index.astype(np.uint8)


def species_mask_from_indices(species: Iterable[int]) -> np.ndarray:
    """`species_mask` selecting LIME's species indices `species` (-1 unranged, -2 ambiguous)."""
    mask = np.zeros(ION_TYPE_VALUES, dtype=bool)
    for index in species:
        index = int(index)
        if index == -1:
            mask[UNRANGED] = True
        elif index == -2:
            mask[AMBIGUOUS] = True
        elif 0 <= index < MAX_ION_TYPES:
            mask[index] = True
        else:
            raise ValueError(f"species index {index} is not -2, -1 or 0 ... {MAX_ION_TYPES - 1}")
    return mask


def positions_from_columns(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """`positions` (N, 3) for `compute_pme3d` from the three coordinate arrays. A read-only view
    without a copy when they are side by side in memory, as the fields x, y, z of the records of an
    .epos file are (`lime_apt.io.epos.read_epos`); else a copy of the same type, byte order
    included (12 or 24 bytes per ion). `ValueError` for arrays of different types or lengths (one
    array would have to convert values)."""
    x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
    if not (x.ndim == y.ndim == z.ndim == 1) or not (x.size == y.size == z.size):
        raise ValueError(f"x, y and z must be 1-D arrays of one length, got shapes {x.shape}, {y.shape}, {z.shape}")
    if not (x.dtype == y.dtype == z.dtype):
        raise ValueError(f"x, y and z must have one type, got {x.dtype}, {y.dtype}, {z.dtype}")
    item = x.dtype.itemsize
    start = x.__array_interface__["data"][0]
    beside = (
        y.__array_interface__["data"][0] == start + item
        and z.__array_interface__["data"][0] == start + 2 * item
        and x.strides == y.strides == z.strides
    )
    if beside and x.size:
        return np.lib.stride_tricks.as_strided(x, shape=(x.size, 3), strides=(x.strides[0], item), writeable=False)
    positions = np.empty((x.size, 3), dtype=x.dtype)  # the type as it is, byte order included
    for column, values in enumerate((x, y, z)):
        positions[:, column] = values
    return positions
