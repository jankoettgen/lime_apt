"""The session of the meta analysis (issue #114): measurements, their metadata and results, in one file.

A session file (`.limecompare`) is a ZIP archive:

- `session.json`: `format` ("lime-compare-session"), `version` (`VERSION`), the LIME version and
  commit that wrote it (`lime_version`, `lime_commit`; the commit since issue #139), the extraction settings common to every measurement (pixel size, tolerance, the isotopes
  chosen by hand per pair, the projection of the local values), the minimum occupancies, the plot's
  choices (`view`, free form; the pairs shown under "pairs"), and per measurement its files, the
  metadata entered by hand, why it failed if it did, and its means, composition, the settings it
  was extracted with, the elements of its local atoms (`elements`, null for a result without them)
  and the field of every charge state pair of its range file (`fields`: the pair as found, the
  isotopes asked for, the means, an error). Strict JSON: a value that is not a number (NaN) is
  written as null.
- `measurements/<id>.npz`: the local counts (`LocalMaps`, with `atoms`, the local atoms of every
  element, where the result has them), the observed multiplicity distribution and the local counts
  and field of every pair (`pair<k>_high`, ... for the k-th of `fields`) of each measurement with a
  result.

Version 1 (issue #114) kept one pair, the same for all measurements, with its field among the means
and the local maps; it is read as a result with that pair's field only (`_from_version_1`), the pair
selected in the plot. Version 2 (issue #125) had no projection (the top view), no local atoms and
no minimum occupancy of a local atom fraction; it is read with the top view and results without
local atoms (`LocalMaps.elements` and `atoms` None), the minimum at its default. Version 3 (issue
#126) adds them. A file without `lime_commit` (written before issue #139) is read as it is: the commit
is a new key, not a new version. Every file is written as the current version.

No dataset is stored: the results are all the meta analysis needs, and a measurement is read again
only to compute it anew. Each file of a measurement is kept with its absolute path and its path
relative to the session file; `load_session` takes the absolute path where it exists, else the
relative one (a folder moved or copied with its session), else keeps the absolute path.

Every file `load_session` cannot read is refused with a `ValueError` that names it and says why: not
a ZIP archive or without `session.json`, of another format, of a newer or unknown version, damaged
or incomplete, or written by the study prototype before version 1 (`studies/issue114_meta`, never
by the app; issue #132). That prototype wrote "version": 1 too, but the arrays of a result under
"maps" instead of "arrays" and without the multiplicity distribution, so it is not read.
Writing goes through a temporary file beside the target, so a failed save leaves the old file.

Metadata (`METADATA`) are entered by hand: an .epos file holds none. The date is proposed from the
file's modification time (`proposed_date`).
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import uuid
import zipfile
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from lime_apt import build_info
from lime_apt.analysis.compare import (
    FIELD_KEYS,
    MEAN_KEYS,
    Extracted,
    ExtractionSettings,
    LocalMaps,
    MinCounts,
    PairField,
    lime_version,
    pair_key,
    pair_label,
)

FORMAT = "lime-compare-session"
VERSION = 3
SUFFIX = ".limecompare"
# Means that are fractions and given in % in the table (the session keeps the fractions)
PERCENT_KEYS = ("pme", "pme_err", "pmi", "pmi_err")

PENDING = "pending"
DONE = "done"
FAILED = "failed"

# The metadata of a measurement: key, name, unit, numeric. All entered by hand.
METADATA = (
    ("label", "Label", "", False),
    ("date", "Date", "", False),
    ("laser_energy_pJ", "Laser pulse energy", "pJ", True),
    ("pulse_rate_kHz", "Pulse rate", "kHz", True),
    ("base_temperature_K", "Base temperature", "K", True),
    ("detection_rate_percent", "Detection rate", "%", True),
    ("specimen", "Material / specimen", "", False),
    ("instrument", "Instrument", "", False),
    ("efficiency", "Detection efficiency", "", True),
    ("efficiency_err", "Efficiency uncertainty", "", True),
    ("note", "Notes", "", False),
)
METADATA_KEYS = tuple(m[0] for m in METADATA)
NUMERIC_METADATA = tuple(m[0] for m in METADATA if m[3])


@dataclass(frozen=True)
class FileRef:
    """A file of a measurement: its absolute `path`, the path `relative` to the session file (None
    before the session is saved, or on another drive), its size (bytes) and modification time (ISO
    8601) as they were when it was added, and for a range file its SHA-256."""

    path: str
    relative: str | None = None
    size: int | None = None
    modified: str | None = None
    sha256: str | None = None

    @property
    def name(self) -> str:
        return Path(self.path).name

    @classmethod
    def of(cls, path: str | Path, with_hash: bool = False) -> FileRef:
        """The reference of an existing file, as it is now."""
        import hashlib

        path = Path(path).resolve()
        stat = path.stat()
        modified = datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec="seconds")
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if with_hash else None
        return cls(str(path), None, stat.st_size, modified, digest)


def proposed_date(ref: FileRef) -> str | None:
    """The date (YYYY-MM-DD) proposed for a measurement: the modification time of its .epos file."""
    return ref.modified[:10] if ref.modified else None


@dataclass
class Measurement:
    """One row of the meta analysis: its files, the metadata entered by hand, and the result once it
    is extracted (`status` DONE), or why it failed (`failure`, `status` FAILED)."""

    id: str
    epos: FileRef
    rrng: FileRef | None = None
    metadata: dict = field(default_factory=dict)
    result: Extracted | None = None
    failure: str | None = None

    @classmethod
    def new(cls, epos: FileRef, rrng: FileRef | None = None, metadata: dict | None = None) -> Measurement:
        values = {"label": Path(epos.path).stem, "date": proposed_date(epos)}
        values.update(metadata or {})
        return cls(uuid.uuid4().hex[:12], epos, rrng, values)

    @property
    def status(self) -> str:
        if self.result is not None:
            return DONE
        return FAILED if self.failure else PENDING

    @property
    def label(self) -> str:
        return str(self.metadata.get("label") or self.epos.name)


@dataclass
class Session:
    """The meta analysis: settings common to all measurements, the minimum occupancies, the
    measurements in table order, and the plot's choices (`view`, free form)."""

    settings: ExtractionSettings
    min_counts: MinCounts = field(default_factory=MinCounts)
    measurements: list[Measurement] = field(default_factory=list)
    view: dict = field(default_factory=dict)


def plain(value):
    """`value` for strict JSON: NaN and infinities as None, tuples as lists, NumPy values as plain."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _nan(value):
    return float("nan") if value is None else value


def _relative(path: str, folder: Path) -> str | None:
    try:
        return os.path.relpath(path, folder)
    except ValueError:  # another drive
        return None


def save_session(session: Session, path: str | Path) -> None:
    """Writes `session` to `path` (module docstring)."""
    path = Path(path).resolve()
    folder = path.parent
    measurements, members = [], {}
    for m in session.measurements:
        files = {}
        for name, ref in (("epos", m.epos), ("rrng", m.rrng)):
            files[name] = None if ref is None else asdict(replace(ref, relative=_relative(ref.path, folder)))
        entry = {"id": m.id, **files, "metadata": m.metadata, "failure": m.failure, "result": None}
        if m.result is not None:
            member = f"measurements/{m.id}.npz"
            fields = {}
            arrays = {name: getattr(m.result.maps, name) for name in LocalMaps.ARRAYS}
            if m.result.maps.atoms is not None:
                arrays["atoms"] = m.result.maps.atoms
            arrays.update({name: getattr(m.result, name) for name in Extracted.DISTRIBUTION})
            for k, (key, kept) in enumerate(m.result.fields.items()):
                fields[key] = {"pair": kept.pair, "requested": kept.requested, "means": kept.means,
                               "error": kept.error, "arrays": f"pair{k}"}  # fmt: skip
                arrays.update({f"pair{k}_{name}": getattr(kept, name) for name in PairField.ARRAYS})
            elements = None if m.result.maps.elements is None else list(m.result.maps.elements)
            entry["result"] = {"settings": m.result.settings, "means": m.result.means, "composition": m.result.composition,
                               "elements": elements, "fields": fields, "arrays": member}  # fmt: skip
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **arrays)
            members[member] = buffer.getvalue()
        measurements.append(entry)
    header = {
        "format": FORMAT,
        "version": VERSION,
        "lime_version": lime_version(),
        "lime_commit": build_info.lime_commit(),
        "saved": datetime.now().astimezone().isoformat(timespec="seconds"),
        "settings": session.settings.to_json(),
        "min_counts": asdict(session.min_counts),
        "view": session.view,
        "measurements": measurements,
    }
    text = json.dumps(plain(header), indent=1, allow_nan=False, ensure_ascii=False)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("session.json", text)
            for member, content in members.items():
                archive.writestr(member, content)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _located(ref: dict | None, folder: Path) -> FileRef | None:
    if ref is None:
        return None
    found = FileRef(**ref)
    if not Path(found.path).exists() and found.relative is not None:
        candidate = (folder / found.relative).resolve()
        if candidate.exists():
            found = replace(found, path=str(candidate))
    return found


def load_session(path: str | Path) -> Session:
    """The session in `path` (module docstring). A `ValueError` that names the file and says why for
    anything that cannot be read as a session; an `OSError` where the file cannot be opened."""
    path = Path(path).resolve()
    name = path.name
    try:
        archive = zipfile.ZipFile(path)
    except OSError:
        raise
    except Exception as exc:  # BadZipFile, or whatever a damaged directory raises
        raise ValueError(f"{name} is not a LIME meta analysis session (not a ZIP archive), or it is damaged.") from exc
    with archive:
        if "session.json" not in archive.namelist():
            raise ValueError(f"{name} is not a LIME meta analysis session (no session.json).")
        try:
            return _read(archive, path)
        except _Refused as exc:
            raise ValueError(f"{name} {exc}") from None
        except MemoryError:
            raise
        except Exception as exc:  # a missing key, a wrong type, a broken member: many kinds
            raise ValueError(f"{name} is damaged or incomplete and cannot be opened ({type(exc).__name__}: {exc}).") from exc


class _Refused(Exception):
    """Why a readable archive is not opened: the text after the file's name."""


def _read(archive: zipfile.ZipFile, path: Path) -> Session:
    header = json.loads(archive.read("session.json"))
    if header.get("format") != FORMAT:  # (a header that is no object fails here: damaged)
        raise _Refused("is not a LIME meta analysis session.")
    version = header.get("version")
    if not isinstance(version, int) or version < 1:
        raise _Refused(f"has an unknown session version ({version!r}); it is damaged or not written by LIME.")
    if version > VERSION:
        raise _Refused(
            f"was written by a newer LIME ({header.get('lime_version', 'unknown')}, session version {version}); "
            f"this LIME reads session versions up to {VERSION}."
        )
    entries = header["measurements"]
    if any("maps" in (stored := entry.get("result") or {}) and "arrays" not in stored for entry in entries):
        raise _Refused(
            "was written by a development version of LIME before the session format was fixed and cannot be "
            "opened. Add the measurements again."
        )
    measurements = []
    for entry in entries:
        result = None
        stored = entry.get("result")
        if stored is not None:
            with np.load(io.BytesIO(archive.read(stored["arrays"]))) as z:
                arrays = {k: z[k] for k in z.files}
            result = _from_version_1(stored, arrays) if version < 2 else _result(stored, arrays)
        epos = _located(entry["epos"], path.parent)
        if epos is None:
            raise ValueError("a measurement without its .epos file")
        measurements.append(Measurement(
            id=entry["id"], epos=epos, rrng=_located(entry.get("rrng"), path.parent),
            metadata=dict(entry.get("metadata") or {}), result=result, failure=entry.get("failure"),
        ))  # fmt: skip
    view = header.get("view") or {}
    if not isinstance(view, dict) or not isinstance(view.get("pairs") or [], list):
        raise TypeError("the plot's choices (view) are not as written")
    view = dict(view)
    old_pair = header["settings"].get("pair") if version < 2 else None
    if old_pair and old_pair.get("element") and "pairs" not in view:
        view["pairs"] = [pair_key(old_pair["element"], old_pair["n_low"])]  # the pair it showed
    min_counts = MinCounts(**{key: int(value) for key, value in header["min_counts"].items()})
    return Session(
        settings=ExtractionSettings.from_json(header["settings"]),
        min_counts=min_counts,
        measurements=measurements,
        view=view,
    )


def _means(stored: dict) -> dict:
    return {k: _nan(v) for k, v in stored.items()}


def _result(stored: dict, arrays: dict) -> Extracted:
    """A result of a session of version 2 or 3 (version 2: without local atoms)."""
    maps = LocalMaps(**{k: arrays[k] for k in LocalMaps.ARRAYS})
    if stored.get("elements") is not None and "atoms" in arrays:  # version 3 (issue #126)
        maps.elements, maps.atoms = tuple(stored["elements"]), arrays["atoms"]
    distribution = {k: arrays[k] for k in Extracted.DISTRIBUTION}
    composition = {k: tuple(_nan(v) for v in pair) for k, pair in stored["composition"].items()}
    fields = {}
    for key, kept in stored.get("fields", {}).items():
        prefix = kept["arrays"]
        requested = kept.get("requested")
        fields[key] = PairField(
            pair=kept["pair"], requested=None if requested is None else tuple(int(i) for i in requested),
            means=_means(kept["means"]), error=kept.get("error"),
            **{name: arrays[f"{prefix}_{name}"] for name in PairField.ARRAYS},
        )  # fmt: skip
    return Extracted(stored["settings"], _means(stored["means"]), composition, maps, **distribution, fields=fields)


def _from_version_1(stored: dict, arrays: dict) -> Extracted:
    """A result of a session of version 1 (issue #114): its one pair (`settings["pair"]`), whose
    means were among the measurement's means and whose local counts and field were among its maps,
    becomes the result's only `PairField`; the settings it was extracted with take the form of the
    current version (the pair's isotopes, if chosen by hand, as that pair's choice)."""
    settings = dict(stored["settings"])
    pair = settings.pop("pair")
    old_requested = settings.get("requested") or {}
    settings["requested"] = ExtractionSettings.from_json(old_requested).to_json() if old_requested else None
    requested = (old_requested.get("pair") or {}).get("isotopes")
    means = _means(stored["means"])
    field_means = {name: means.pop(name, float("nan")) for name in FIELD_KEYS}
    maps = LocalMaps(**{k: arrays[k] for k in LocalMaps.ARRAYS})
    distribution = {k: arrays[k] for k in Extracted.DISTRIBUTION}
    composition = {k: tuple(_nan(v) for v in pair) for k, pair in stored["composition"].items()}
    key = pair_key(pair["element"], pair["n_low"])
    kept = PairField(
        pair=pair, requested=None if requested is None else tuple(int(i) for i in requested), means=field_means,
        high=arrays["field_high"], low=arrays["field_low"], field=arrays["field"], field_err=arrays["field_err"],
    )  # fmt: skip
    return Extracted(settings, means, composition, maps, **distribution, fields={key: kept})


# -- table ----------------------------------------------------------------------------------------

# The table's column names (issue #142): words, the unit in square brackets. A metadata key that is
# not one of `METADATA` (from a session file) is its own column name.
_METADATA_COLUMNS = {
    "label": "Label", "date": "Date", "laser_energy_pJ": "Laser energy [pJ]", "pulse_rate_kHz": "Pulse rate [kHz]",
    "base_temperature_K": "Base temperature [K]", "detection_rate_percent": "Detection rate [%]",
    "specimen": "Material / specimen", "instrument": "Instrument", "efficiency": "Detection efficiency",
    "efficiency_err": "Detection efficiency error", "note": "Notes",
}  # fmt: skip
_MEAN_COLUMNS = {
    "n_ions": "Ions", "n_events": "Events", "pme": "PME [%]", "pme_err": "PME error [%]", "pmi": "PMI [%]",
    "pmi_err": "PMI error [%]", "n_ranged": "Ranged ions", "n_unranged": "Unranged ions",
    "n_ambiguous": "Ambiguous ions", "mean_fragment_size": "Mean fragment size [atoms/ion]",
    "mean_fragment_size_err": "Mean fragment size error [atoms/ion]",
}  # fmt: skip
_FIELD_COLUMNS = {
    "field": "field [V/nm]", "field_err": "field error [V/nm]", "field_err_poisson": "field error, Poisson [V/nm]",
    "csr": "charge state ratio", "csr_err": "charge state ratio error",
    "csr_err_poisson": "charge state ratio error, Poisson", "n_high": "higher-charge ions", "n_low": "lower-charge ions",
}  # fmt: skip


def measurement_table(session: Session, pairs: list[str] | None = None) -> dict[str, list]:
    """One row per measurement: the metadata (every field of `METADATA`, then any other key), files
    and status, the means (`MEAN_KEYS`; PME and PMI with their errors in %), the
    atom fraction (0-1) of every element with its error, and for each pair of `pairs` (keys; None: every
    pair of any result) its field: the isotopes as found in the measurement's range file, whether
    an overlap is flagged, `FIELD_KEYS`, and why it failed ("Sb ++/+ field", ...). None where a
    measurement has no value."""
    rows = session.measurements
    extra = sorted({k for m in rows for k in m.metadata} - set(METADATA_KEYS))
    columns: dict[str, list] = {_METADATA_COLUMNS.get(key, key): [m.metadata.get(key) for m in rows]
                                for key in (*METADATA_KEYS, *extra)}  # fmt: skip
    columns["EPOS file"] = [m.epos.name for m in rows]
    columns["Range file"] = [None if m.rrng is None else m.rrng.name for m in rows]
    columns["Status"] = [m.status for m in rows]

    columns["Pixel size [nm]"] = [None if m.result is None else m.result.settings["pixel_size"] for m in rows]

    def mean(m, key):
        if m.result is None:
            return None
        value = m.result.means.get(key)
        return None if value is None or (isinstance(value, float) and math.isnan(value)) else value

    for key in MEAN_KEYS:
        if key in PERCENT_KEYS:  # a fraction, given in % as everywhere it is shown
            columns[_MEAN_COLUMNS[key]] = [None if (v := mean(m, key)) is None else 100.0 * v for m in rows]
        else:
            columns[_MEAN_COLUMNS[key]] = [mean(m, key) for m in rows]
    elements = sorted({e for m in rows if m.result is not None for e in m.result.composition})
    for element in elements:  # fractions 0-1, unlike PME and PMI
        values = [None if m.result is None else m.result.composition.get(element) for m in rows]
        columns[f"Atom fraction {element}"] = [None if v is None else v[0] for v in values]
        columns[f"Atom fraction {element} error"] = [None if v is None else v[1] for v in values]
    if pairs is None:
        pairs = sorted({key for m in rows if m.result is not None for key in m.result.fields})
    for key in pairs:
        label = pair_label(key)
        kept = [None if m.result is None else m.result.fields.get(key) for m in rows]
        columns[f"{label} isotopes"] = [None if f is None or f.error else " ".join(str(i) for i in f.pair["isotopes"]) for f in kept]
        columns[f"{label} overlap flagged"] = [None if f is None or f.error else bool(f.pair.get("flagged")) for f in kept]
        for name in FIELD_KEYS:
            values = [None if f is None else f.means.get(name) for f in kept]
            columns[f"{label} {_FIELD_COLUMNS[name]}"] = [None if v is None or (isinstance(v, float) and math.isnan(v)) else v for v in values]
        columns[f"{label} failure"] = [None if f is None else f.error for f in kept]
    return columns


def write_table_csv(columns: dict[str, list], path: str | Path) -> None:
    """The table as plain CSV (comma, decimal point, numbers in full precision, empty where None).
    The app writes it through its own table export instead, with the metadata of the export."""
    names = list(columns)
    n = len(next(iter(columns.values()))) if columns else 0

    def cell(value):
        if value is None:
            return ""
        if isinstance(value, float):
            return "" if math.isnan(value) else repr(value)
        return str(value)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(names)
        for k in range(n):
            writer.writerow([cell(columns[name][k]) for name in names])
