"""Background loading of a dataset (an .epos file plus an optional .rrng file).

Runs on a `QThread` so the main window stays responsive while a file is
being read; see "Code conventions" in CONTRIBUTING.md.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import Signal

from lime_apt.app._busy import BusyThread
from lime_apt.app._peak_width import PeakWidthSetting
from lime_apt.app._result_cache import ResultCache
from lime_apt.app._shared_computations import SharedComputations
from lime_apt.core.number_format import format_number
from lime_apt.io.epos import EposData, read_epos
from lime_apt.io.rrng import RrngData, filter_species, read_rrng


@dataclass(frozen=True)
class DatasetSource:
    """The files a dataset was loaded from, as they were when it was loaded.

    Recorded by `LoadWorker` before the files are read, so an exported plot's parameters
    (`_plot_export.py`) describe the data actually loaded even if a file changes afterwards.
    The .epos file is identified by name, size and modification time, not by a hash: at up to
    4.4 GB a hash would add a second full read to every load. The range file is small and gets
    its SHA-256.
    """

    epos_name: str
    epos_size: int  # bytes
    epos_modified: str  # ISO 8601, local time with UTC offset
    rrng_name: str | None = None
    rrng_sha256: str | None = None


def describe_source(epos_path: Path, rrng_path: Path | None) -> DatasetSource:
    """Name, size and modification time of `epos_path`; name and SHA-256 of `rrng_path`."""
    stat = Path(epos_path).stat()
    modified = datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec="seconds")
    rrng_name = rrng_sha256 = None
    if rrng_path is not None:
        rrng_name = Path(rrng_path).name
        rrng_sha256 = hashlib.sha256(Path(rrng_path).read_bytes()).hexdigest()
    return DatasetSource(Path(epos_path).name, stat.st_size, modified, rrng_name, rrng_sha256)


@dataclass
class Dataset:
    """One loaded .epos file plus its optional .rrng ranges, as shown in the dataset list.

    `disabled_species` holds the names of species the user has deselected
    in `species_selector_view.SpeciesSelectorView`, per dataset (not a
    global setting and not tied to any one view). It is never applied to
    `ranges` directly — that stays exactly what was read from the file, so
    it can be restored in full — but every species-aware view reads
    `effective_ranges` instead, where the deselected species' own ranges
    are simply absent (`lime_apt.io.rrng.filter_species`).
    """

    name: str
    epos: EposData
    ranges: RrngData | None
    disabled_species: set[str] = field(default_factory=set)
    # `event_pairs(mult, event)` of this dataset, computed by whichever view needs it first and
    # shared by all of them (`shared_pairs`, `remember_pairs`): 8 bytes per pair, held once.
    pairs: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False, compare=False)
    # Computed Saxey and pair correlation results of this dataset (`_result_cache`), kept until the
    # dataset is closed: a reload builds a new `Dataset`, `MainWindow._remove_dataset` clears it.
    results: ResultCache = field(default_factory=ResultCache, repr=False, compare=False)
    # Computations several views ask for (the count of "Decay channels", the track searches): each
    # runs at most once at a time, whoever asked first (`_shared_computations`, issue #94).
    shared: SharedComputations = field(default_factory=SharedComputations, repr=False, compare=False)
    # The files it was loaded from (`LoadWorker`); None for a dataset built in code (tests).
    source: DatasetSource | None = field(default=None, compare=False)
    # FWHM/m, once per dataset: entered or estimated, shown and changed alike by the multiplicity
    # view's dissociation tile and the Saxey view's "Decay channels" (`_peak_width`, issue #98).
    peak_width: PeakWidthSetting = field(default_factory=PeakWidthSetting, repr=False, compare=False)

    @property
    def n_ions(self) -> int:
        return self.epos.mult.size

    @property
    def n_events(self) -> int:
        return int(self.epos.event[-1]) + 1 if self.epos.event.size else 0

    @property
    def n_species(self) -> int | None:
        return len(self.ranges.species_names) if self.ranges is not None else None

    @property
    def effective_ranges(self) -> RrngData | None:
        """`self.ranges` with every disabled species' own ranges removed.

        This is what every species-aware view (`mass_spectrum_view`,
        `multiplicity_view`, `composition_view`, `coevaporation_view`,
        `saxey_view`) should read instead of `ranges` directly, so a
        species deselected in `species_selector_view` is treated as
        though its ranges were never in the file, everywhere at once.
        """
        if self.ranges is None:
            return None
        return filter_species(self.ranges, self.disabled_species)

    def label(self) -> str:
        text = f"{self.name}  ({format_number(self.n_ions, grouped=True)} ions, {format_number(self.n_events, grouped=True)} events"
        if self.n_species is not None:
            text += f", {self.n_species} species"
        return text + ")"


class LoadWorker(BusyThread):
    """Reads an .epos file, and optionally a .rrng file, off the GUI thread."""

    status = Signal(str)
    finished_dataset = Signal(object)
    failed = Signal(str)

    def __init__(
        self, epos_path: Path, rrng_path: Path | None = None, parent=None
    ) -> None:
        super().__init__(parent)
        self._epos_path = epos_path
        self._rrng_path = rrng_path

    def run(self) -> None:
        try:
            self.status.emit(f"Loading {self._epos_path.name}...")
            source = describe_source(self._epos_path, self._rrng_path)
            epos = read_epos(self._epos_path)

            ranges = None
            if self._rrng_path is not None:
                self.status.emit(f"Loading {self._rrng_path.name}...")
                ranges = read_rrng(self._rrng_path)
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return

        dataset = Dataset(name=self._epos_path.name, epos=epos, ranges=ranges, source=source)
        self.finished_dataset.emit(dataset)


def shared_pairs(dataset) -> tuple[np.ndarray, np.ndarray] | None:
    """The dataset's cached within-event pairs, or None if no view has computed them yet."""
    return getattr(dataset, "pairs", None)


def remember_pairs(dataset, pairs: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Store `pairs` as the dataset's shared pairs unless it has some already; return the ones
    to use. Two views that computed them at the same time both end up on the first result, the
    other's copy is then freed."""
    held = getattr(dataset, "pairs", None)
    if held is not None:
        return held
    try:
        dataset.pairs = pairs
    except AttributeError:  # a dataset stand-in without the field: nothing to share with
        pass
    return pairs
