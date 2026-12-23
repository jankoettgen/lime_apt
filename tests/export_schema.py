"""The frozen schema of LIME's exports (issue #139): column names, section names and keys.

Scripts read exported files by their column names and keys. Those names come from axis labels,
units and control captions, so a renamed label would change an export without anyone noticing.
`tests/test_export_schema.py` therefore compares what every export writes today with the reference
files in `tests/reference/export_schema/`, one per plot (`<View>__<Plot>.json`, with `__<state>`
for a plot recorded in a further state of its view) and per table (`<View>__table_<Title>.json`):

- a plot's picture (the parameters embedded in its PNG, the same text as in SVG, PDF and the
  metadata file): the section names, and the keys of [LIME], [Dataset], [Range file], [Parameters]
  and [Export];
- a plot's data export: the column header (the same in "CSV" and "CSV for Excel (German locale)",
  checked), the section names and the keys of [Data];
- a table export (the Interface tab's features, the meta analysis' measurements and fit
  parameters): the column header of both kinds, the section names and the keys of [LIME], [Table],
  [Dataset], [Range file], [Parameters] and [Data].

No value goes into a reference (sizes, times, the commit, counts): only names. A name built from the
test data (an element, a charge state pair) is that of the synthetic data used here. Each plot is
recorded in the state named; a mode of a view not listed in `CASES` is not frozen.

Rewrite the references by hand only, after a change that is meant (see the test's message):

    uv run python tests/export_schema.py --write [CASE ...]
"""

from __future__ import annotations

import csv
import io
import json
import re
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TESTS = Path(__file__).resolve().parent
REFERENCE_DIR = TESTS / "reference" / "export_schema"
DEFAULT_STATE = "default"

PICTURE_SECTIONS = ("LIME", "Dataset", "Range file", "Parameters", "Export")
DATA_SECTIONS = ("Data",)
TABLE_SECTIONS = ("LIME", "Table", "Dataset", "Range file", "Parameters", "Data")

# The rule (user guide, appendix C, "Stability of the export formats"), repeated in every message.
RULE = """\
Exported files are read by scripts, which find columns and keys by these names; a renamed axis
label, unit or control caption changes them, and nothing else would notice (issue #139).
- Not meant: restore the label, unit or caption (or the key in the view's plot_parameters()).
- Meant, and only new keys, columns or sections: the export format stays {version}.
- Meant, and a key, column or section renamed or removed, or a unit or meaning changed: raise
  EXPORT_FORMAT in src/lime_apt/app/_plot_export.py to {next} and add an entry under "Export format"
  in CHANGELOG.md.
Then rewrite the references and review them in the diff:
    uv run python tests/export_schema.py --write {case}"""


# -- reading an export back ----------------------------------------------------------------------------


def parse_metadata(lines: list[str]) -> tuple[list[str], dict[str, list[str]], dict[str, str]]:
    """(section names in order, the keys of each section in order, the [LIME] values) of the
    metadata text `lines` (`key = value` under `[section]`; a CSV's `# ` taken off first)."""
    sections: list[str] = []
    keys: dict[str, list[str]] = {}
    lime: dict[str, str] = {}
    current = None
    for raw in lines:
        line = raw[2:] if raw.startswith("# ") else raw.lstrip("#")
        match = re.fullmatch(r"\[(.+)\]", line)
        if match:
            current = match.group(1)
            sections.append(current)
            keys[current] = []
        elif current is not None and " = " in line:
            key, value = line.split(" = ", 1)
            keys[current].append(key)
            if current == "LIME":
                lime[key] = value
    return sections, keys, lime


def read_csv(path: Path, delimiter: str) -> tuple[list[str], list[str]]:
    """(comment lines, header) of an exported CSV."""
    text = path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    comments = [line for line in lines if line.startswith("#")]
    body = [line for line in lines if not line.startswith("#")]
    header = next(csv.reader(io.StringIO(body[0]), delimiter=delimiter))
    return comments, header


def _png_text(path: Path) -> str:
    from test_plot_export import _png_text_chunks

    from lime_apt.app._plot_export import PNG_KEYWORD

    return _png_text_chunks(path.read_bytes())[PNG_KEYWORD]


def _check_format_version(lime: dict[str, str], what: str) -> None:
    from lime_apt.app._plot_export import EXPORT_FORMAT

    assert lime.get("export format") == str(EXPORT_FORMAT), f"{what}: [LIME] export format = {lime.get('export format')!r}"


def plot_schema(entry, folder: Path) -> dict:
    """What a plot's exports write: its picture's metadata and, for a 2D plot, its data's."""
    from lime_apt.app._plot_data import CSV, CSV_EXCEL_DE, export_data
    from lime_apt.app._plot_export import PNG, ExportSettings, export_plot

    stem = re.sub(r"[^A-Za-z0-9]+", "_", entry.title)
    (picture,) = export_plot(entry, folder / f"{stem}.png", ExportSettings(fmt=PNG, dpi=40, write_metadata_file=False))
    sections, keys, lime = parse_metadata(_png_text(picture).splitlines())
    _check_format_version(lime, f"{entry.title}, picture")
    out = {"picture": {"sections": sections, **{name: keys.get(name, []) for name in PICTURE_SECTIONS}}}
    if entry.has_data:
        headers, all_keys = {}, {}
        for kind, delimiter in ((CSV, ","), (CSV_EXCEL_DE, ";")):
            path = export_data(entry, folder / f"{stem}_{kind}.csv", kind)
            comments, headers[kind] = read_csv(path, delimiter)
            data_sections, all_keys[kind], lime = parse_metadata(comments)
            _check_format_version(lime, f"{entry.title}, data ({kind})")
        assert headers[CSV] == headers[CSV_EXCEL_DE], f"{entry.title}: the two kinds of CSV have other columns"
        assert all_keys[CSV] == all_keys[CSV_EXCEL_DE], f"{entry.title}: the two kinds of CSV have other keys"
        for name in ("LIME", "Dataset", "Range file", "Parameters"):
            assert all_keys[CSV][name] == keys[name], f"{entry.title}: [{name}] of the data export is not the picture's"
        out["data"] = {"sections": data_sections, "Data": all_keys[CSV]["Data"], "columns": headers[CSV]}
    return out


def table_schema(owner, title: str, columns: dict, parameters: dict, folder: Path) -> dict:
    from lime_apt.app._plot_data import CSV, CSV_EXCEL_DE, export_table

    headers, all_keys, all_sections = {}, {}, {}
    for kind, delimiter in ((CSV, ","), (CSV_EXCEL_DE, ";")):
        path = export_table(owner, title, columns, parameters, folder / f"table_{title}_{kind}.csv", kind)
        comments, headers[kind] = read_csv(path, delimiter)
        all_sections[kind], all_keys[kind], lime = parse_metadata(comments)
        _check_format_version(lime, f"table {title} ({kind})")
    assert headers[CSV] == headers[CSV_EXCEL_DE] and all_keys[CSV] == all_keys[CSV_EXCEL_DE], title
    keys = all_keys[CSV]
    return {"table": {"sections": all_sections[CSV], **{name: keys.get(name, []) for name in TABLE_SECTIONS}, "columns": headers[CSV]}}


# -- the cases: every view with an export, in the states in which its plots show data ------------------


@dataclass
class Snapshot:
    """A view in one state: record `plots` (titles; None: every plot shown with data, or a 3D image
    shown) and `tables` (title, columns, parameters)."""

    view: object
    state: str = DEFAULT_STATE
    plots: tuple[str, ...] | None = None
    tables: tuple[tuple[str, Callable[[], dict], Callable[[], dict]], ...] = ()


@dataclass
class Case:
    name: str
    view_class: str
    snapshots: Callable[[Path], Iterator[Snapshot]]
    tables: tuple[str, ...] = field(default=())


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _pump_until_idle(app=None, seconds: float = 60.0) -> None:
    from test_plot_export_views import _pump_until_idle as pump

    pump(app or _app(), seconds)


def _wait(condition, what: str, timeout: float = 60.0) -> None:
    app = _app()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            app.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {what}")


def _with_source(name: str, epos_path: Path, ranges, folder: Path):
    """A dataset as the app loads it: with its files (`describe_source`) -- a range file written
    beside it if the test data come without one, so that [Range file] has its keys."""
    from lime_apt.app.load_worker import Dataset, describe_source
    from lime_apt.io.epos import read_epos

    rrng = folder / f"{Path(name).stem}.rrng"
    if not rrng.exists():
        rrng.write_text("[Ions]\nNumber=1\nIon1=Al\n[Ranges]\nNumber=1\nRange1=26.0000 28.0000 Vol:0.01661 Al:1 Color:FF0000\n")
    return Dataset(name=name, epos=read_epos(epos_path), ranges=ranges, source=describe_source(epos_path, rrng))


def _standard_dataset(folder: Path):
    """The dataset of `test_plot_export_views` (3000 ions, Al and Ni), with its files."""
    from test_plot_export_views import _dataset

    return _dataset(folder)


def _shown(module: str, name: str, dataset=None, size=(1400, 1000)):
    import importlib

    view = getattr(importlib.import_module(f"lime_apt.app.{module}"), name)()
    view.resize(*size)
    view.show()
    if dataset is not None:
        view.set_dataset(dataset)
    _pump_until_idle()
    return view


def _choose(combo, data) -> None:
    index = combo.findData(data)
    assert index >= 0, data
    combo.setCurrentIndex(index)


def _simple(module: str, name: str) -> Callable[[Path], Iterator[Snapshot]]:
    def snapshots(folder: Path) -> Iterator[Snapshot]:
        yield Snapshot(_shown(module, name, _standard_dataset(folder)))

    return snapshots


def _mass_spectrum(folder: Path) -> Iterator[Snapshot]:
    from lime_apt.app.mass_spectrum_view import AXIS_TOF

    view = _shown("mass_spectrum_view", "MassSpectrumView", _standard_dataset(folder))
    yield Snapshot(view)
    _choose(view._x_axis_combo, AXIS_TOF)
    _pump_until_idle()
    yield Snapshot(view, "tof", ("Mass spectrum",))


def _multiplicity(folder: Path) -> Iterator[Snapshot]:
    view = _shown("multiplicity_view", "MultiplicityView", _standard_dataset(folder))
    yield Snapshot(view)
    view._correction_checkbox.setChecked(True)
    view._split_panel.set_expanded(True)
    _pump_until_idle()
    yield Snapshot(view, "split events", ("Time to the following event", "Late ions per multiplicity"))


def _pair_correlation(folder: Path) -> Iterator[Snapshot]:
    view = _shown("detector_view", "PairCorrelationView", _standard_dataset(folder))
    yield Snapshot(view)
    _choose(view._mode_combo, "successive_singles")
    _pump_until_idle()
    yield Snapshot(view, "successive singles", ("Pair correlation",))


def _correlations(folder: Path) -> Iterator[Snapshot]:
    view = _shown("correlations_view", "CorrelationsView", _standard_dataset(folder))
    yield Snapshot(view)
    _choose(view._mode_combo, "pme_profile")
    view._min_ions_spin.setValue(view._min_ions_spin.minimum())  # 3000 ions: few per bin
    _pump_until_idle()
    yield Snapshot(view, "PME profile", ("PME profile",))


def _pme_volume(folder: Path) -> Iterator[Snapshot]:
    from lime_apt.app.pme_volume_view import DISPLAY_2D

    view = _shown("pme_volume_view", "PmeVolumeView", _standard_dataset(folder))
    view._histogram_panel.set_expanded(True, remember=False)  # the histogram (issue #152) exports once it is shown
    _pump_until_idle()
    yield Snapshot(view)
    _choose(view._display_combo, DISPLAY_2D)
    _pump_until_idle()
    yield Snapshot(view, "2D", ("2D map",))


def _saxey(folder: Path) -> Iterator[Snapshot]:
    """On the synthetic dissociation of `test_saxey_decay_channels` (a decay channel CoNb 2+ ->
    Co+ + Nb+), with "Decay channels" computed."""
    import synthetic_dissociation as sd
    from test_saxey_decay_channels import F, _wait_decay, _write_epos

    m_n, mult, event = sd.dataset(40_000, decays=1200, seed=0, rel_fwhm=F)
    path = folder / "decays.epos"
    _write_epos(path, m_n, mult, event)
    view = _shown("saxey_view", "SaxeyView")
    view._mass_hi_spin.setValue(200.0)
    view.set_dataset(_with_source(path.name, path, sd.ranges(F), folder))
    _pump_until_idle()
    yield Snapshot(view)
    view._decay_panel.set_manual_width(F)
    view._decay_panel.set_expanded(True)
    view._decay_panel._compute_button.click()
    _wait_decay(_app(), view)
    _pump_until_idle()
    yield Snapshot(view, "decay channels", ("Excess per decay channel",))


def _field(folder: Path) -> Iterator[Snapshot]:
    """On the data of `test_field_view` (Al 3+/2+, Sb 2+/1+), the first pair shown."""
    from test_field_view import RRNG, _write_epos

    from lime_apt.io.rrng import read_rrng

    _write_epos(folder / "field.epos", rare_al3=True)
    (folder / "field.rrng").write_text(RRNG)
    dataset = _with_source("field.epos", folder / "field.epos", read_rrng(folder / "field.rrng"), folder)
    view = _shown("field_view", "FieldView")
    view._bin_spin.setValue(8.0)
    view.set_dataset(dataset)
    _pump_until_idle()
    view._pair_combo.setCurrentIndex(0)
    view._course_sections_spin.setValue(10)
    _pump_until_idle()
    yield Snapshot(view)


def _interface_dataset(folder: Path, data, name: str, ranges=None, m_n=None):
    from synthetic import make_epos_file

    from lime_apt.io.epos import EPOS_DTYPE

    path = folder / f"{name}.epos"
    make_epos_file(path, np.bincount(data.event), seed=0)
    records = np.fromfile(path, dtype=EPOS_DTYPE)
    records["x"], records["y"], records["z"] = data.x, data.y, data.z
    if m_n is not None:
        records["m_n"] = m_n
    records.tofile(path)
    return _with_source(path.name, path, ranges, folder)


def _interface(folder: Path) -> Iterator[Snapshot]:
    """The plane mode on a layered specimen (`test_interface_plane_mode`), then its cylinder ROI;
    the isosurface mode on two spheres (`test_interface_isosurface`), with its feature table; the
    plane mode again with a range file, its proxigram of several quantities (issue #148)."""
    import synthetic_isosurface as synth
    from test_app import _showing
    from test_interface_isosurface import _iso_idle, _iso_view, _two_spheres

    from lime_apt.app.interface_view import (
        _PROFILE_CYLINDER,
        InterfaceResult,
        InterfaceView,
    )

    view = InterfaceView()
    view.resize(1400, 1000)
    view._bin_size_spin.setValue(2.0)
    view._min_counts_spin.setValue(5)
    view._sigma_spin.setValue(4.0)
    view._threshold_spin.setValue(0.6)
    view._proxigram_max_distance_spin.setValue(20.0)
    view._proxigram_bin_width_spin.setValue(0.5)
    _showing(view)
    view.set_dataset(_interface_dataset(folder, synth.layered(seed=21, radius=20.0, rim=2.0), "layered"))
    _wait(lambda: view._running_method is None and isinstance(view._last_result, InterfaceResult), "the plane")
    _pump_until_idle()
    yield Snapshot(view)
    _choose(view._profile_combo, _PROFILE_CYLINDER)
    _wait(lambda: view._running_method is None, "the cylinder profile")
    _pump_until_idle()
    yield Snapshot(view, "cylinder", ("Proxigram",))

    iso = _iso_view()
    iso.resize(1400, 1000)
    iso.set_dataset(_interface_dataset(folder, _two_spheres(), "spheres"))
    _wait(lambda: _iso_idle(iso) and iso._last_result.features, "the features")
    _pump_until_idle()
    yield Snapshot(
        iso, "isosurface", ("3D image", "Proxigram"),
        (("Features", iso._feature_table_columns, iso.plot_parameters),),
    )  # fmt: skip

    from test_interface_proxigram_quantities import MASS, _ranges

    layered = synth.layered(seed=21, radius=20.0, rim=2.0)
    species = np.random.default_rng(3).integers(0, 3, layered.x.size)
    several = InterfaceView()
    several.resize(1400, 1000)
    several._bin_size_spin.setValue(2.0)
    several._min_counts_spin.setValue(5)
    several._sigma_spin.setValue(4.0)
    several._threshold_spin.setValue(0.6)
    several._proxigram_max_distance_spin.setValue(20.0)
    several._proxigram_bin_width_spin.setValue(0.5)
    # the views before stored their mode and profile (the settings of one case are shared)
    _choose(several._mode_combo, "plane")
    _choose(several._profile_combo, "proxigram")
    several._quantity_button.set_selection({"pme": True, "ions": ["FeO"], "elements": ["Fe"]})
    _showing(several)
    several.set_dataset(_interface_dataset(folder, layered, "layered_ranged", _ranges(), MASS[species]))
    _wait(
        lambda: several._running_method is None and isinstance(several._last_result, InterfaceResult)
        and several._last_proxigram_result is not None and len(several._last_proxigram_result.shown) == 3,
        "the proxigram of several quantities",
    )  # fmt: skip
    _pump_until_idle()
    yield Snapshot(several, "quantities", ("Proxigram",))


def _meta_analysis(folder: Path) -> Iterator[Snapshot]:
    """Four measurements of `test_meta_analysis_view` (Al, rising field), computed, with a fit."""
    from test_issue114_meta import RRNG, _dataset
    from test_meta_analysis_view import _settle, _write_epos

    from lime_apt.app.meta_analysis_view import MetaAnalysisView

    paths = []
    for k in range(4):
        data, _ = _dataset(folder, seed=k)
        path = folder / f"m{k}.epos"
        _write_epos(path, data, extra_high=40 * k, seed=k)
        paths.append(str(path))
    (folder / "al.rrng").write_text(RRNG)
    app = _app()
    view = MetaAnalysisView()
    view.resize(1400, 1000)
    view.show()
    view.add_measurements(paths, str(folder / "al.rrng"))
    _settle(app, view)
    for k, m in enumerate(view.measurements()):
        m.metadata["laser_energy_pJ"] = 10.0 * (k + 1)
    view._pixel_spin.setValue(10.0)
    view.compute()
    _settle(app, view)
    _pump_until_idle()
    yield Snapshot(
        view, DEFAULT_STATE, None,
        (("Measurements", view.table_columns, view.plot_parameters), ("Fit parameters", view._fit_columns, view.plot_parameters)),
    )  # fmt: skip


CASES = (
    Case("MassSpectrumView", "MassSpectrumView", _mass_spectrum),
    Case("MultiplicityView", "MultiplicityView", _multiplicity),
    Case("PulseStatisticsView", "PulseStatisticsView", _simple("pulse_statistics_view", "PulseStatisticsView")),
    Case("DeadTimeView", "DeadTimeView", _simple("detector_view", "DeadTimeView")),
    Case("SaxeyView", "SaxeyView", _saxey),
    Case("CorrelationsView", "CorrelationsView", _correlations),
    Case("PairCorrelationView", "PairCorrelationView", _pair_correlation),
    Case("CoevaporationView", "CoevaporationView", _simple("coevaporation_view", "CoevaporationView")),
    Case("SuccessionView", "SuccessionView", _simple("succession_view", "SuccessionView")),
    Case("FieldView", "FieldView", _field),
    Case("InterfaceView", "InterfaceView", _interface, tables=("Features",)),
    Case("PmeVolumeView", "PmeVolumeView", _pme_volume),
    Case("MetaAnalysisView", "MetaAnalysisView", _meta_analysis, tables=("Measurements", "Fit parameters")),
)


# -- collecting and comparing --------------------------------------------------------------------------


def reference_name(view_class: str, title: str, state: str = DEFAULT_STATE, table: bool = False) -> str:
    def safe(text: str) -> str:
        return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")

    name = f"{view_class}__{'table_' if table else ''}{safe(title)}"
    return name + ("" if state == DEFAULT_STATE else f"__{safe(state)}")


def _has_data(entry) -> bool:
    if entry.is_gl:
        return entry.busy_reason() is None
    from test_plot_data import _has_data as shows_data

    return shows_data(entry)


def collect(case: Case, folder: Path) -> dict[str, dict]:
    """Reference name -> schema, for every snapshot of `case`. Fails, naming it, for a registered
    plot of the view that no snapshot recorded, and for a plot asked for that shows nothing."""
    from test_app import _close_widget

    from lime_apt.app._plot_export import EXPORT_FORMAT, exportable_plots

    out: dict[str, dict] = {}
    views: list = []
    recorded: dict[int, set[str]] = {}
    try:
        for snapshot in case.snapshots(folder):
            view = snapshot.view
            if all(v is not view for v in views):
                views.append(view)
            done = recorded.setdefault(id(view), set())
            work = folder / f"export_{len(out)}"
            work.mkdir(exist_ok=True)
            for entry in exportable_plots(view):
                wanted = snapshot.plots is None or entry.title in snapshot.plots
                if not wanted:
                    continue
                if not _has_data(entry):
                    assert snapshot.plots is None, f"{case.name}: {entry.title} shows no data in the state {snapshot.state!r}"
                    continue
                name = reference_name(case.view_class, entry.title, snapshot.state)
                out[name] = {"view": case.view_class, "plot": entry.title, "state": snapshot.state, "export format": EXPORT_FORMAT,
                             **plot_schema(entry, work)}  # fmt: skip
                done.add(entry.title)
            for title, columns, parameters in snapshot.tables:
                name = reference_name(case.view_class, title, snapshot.state, table=True)
                out[name] = {"view": case.view_class, "table title": title, "state": snapshot.state, "export format": EXPORT_FORMAT,
                             **table_schema(view, title, columns(), parameters(), work)}  # fmt: skip
        titles = {e.title for v in views for e in exportable_plots(v)}
        missing = sorted(titles - set().union(*recorded.values()))
        assert not missing, f"{case.name}: plots no state of the case records (they show no data): {missing}"
        return out
    finally:
        for view in reversed(views):
            _close_widget(view)


def differences(reference: dict, actual: dict) -> tuple[list[str], bool]:
    """(what changed, one line each; whether only names were added)."""
    lines: list[str] = []
    only_added = True
    for part in ("picture", "data", "table"):
        ref, act = reference.get(part), actual.get(part)
        if ref is None and act is None:
            continue
        if ref is None or act is None:
            lines.append(f"{part}: {'no longer written' if act is None else 'written now, not in the reference'}")
            only_added = only_added and ref is None
            continue
        for key in dict.fromkeys([*ref, *act]):
            old, new = ref.get(key, []), act.get(key, [])
            if old == new:
                continue
            what = {"columns": "columns", "sections": "sections"}.get(key, f"keys of [{key}]")
            removed = [x for x in old if x not in new]
            added = [x for x in new if x not in old]
            parts = []
            if removed:
                parts.append(f"removed {removed}")
            if added:
                parts.append(f"added {added}")
            if not parts or [x for x in new if x in old] != [x for x in old if x in new]:
                parts.append(f"order {old} -> {new}")
            lines.append(f"{part}, {what}: " + "; ".join(parts))
            only_added = only_added and not removed and [x for x in new if x in old] == old
    return lines, only_added


def message(case: str, name: str, reference: dict | None, actual: dict | None) -> str:
    from lime_apt.app._plot_export import EXPORT_FORMAT

    rule = RULE.format(version=EXPORT_FORMAT, next=EXPORT_FORMAT + 1, case=case)
    if reference is None:
        return f"The export {name} has no reference in {REFERENCE_DIR.relative_to(TESTS.parent)}: a new plot, table or state.\n{rule}"
    if actual is None:
        return f"The export {name} of the reference is no longer written: a plot, table or state removed or renamed.\n{rule}"
    if reference.get("export format") != EXPORT_FORMAT:
        return (f"The reference {name} is of export format {reference.get('export format')}, the code writes "
                f"{EXPORT_FORMAT}: rewrite the references.\n{rule}")  # fmt: skip
    lines, only_added = differences(reference, actual)
    title = actual.get("plot") or actual.get("table title")
    head = f"The export schema of {actual['view']}: {title} (state {actual['state']!r}) has changed:"
    kind = (
        "Only names were added." if only_added else
        f"Names were removed, renamed or reordered: if this is meant, the export format becomes {EXPORT_FORMAT + 1}."
    )  # fmt: skip
    return "\n".join([head, *(f"  - {line}" for line in lines), kind, rule])


def load_reference(name: str) -> dict | None:
    path = REFERENCE_DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_reference(name: str, schema: dict) -> Path:
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    path = REFERENCE_DIR / f"{name}.json"
    path.write_text(json.dumps(schema, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return path


def references_of(case: Case) -> list[str]:
    return sorted(p.stem for p in REFERENCE_DIR.glob(f"{case.view_class}__*.json"))


def _main(argv: list[str]) -> int:
    """`--write [CASE ...]`: collect the cases (all, or those named) and rewrite their references."""
    import os
    import shutil
    import tempfile

    if "--write" not in argv:
        print(__doc__)
        return 2
    names = [a for a in argv if not a.startswith("--")]
    sys.path.insert(0, str(TESTS))
    folder = Path(tempfile.mkdtemp(prefix="lime-export-schema-"))
    from lime_apt.app._settings_common import isolate_settings

    isolate_settings(folder / "settings")
    _app()
    try:
        for case in CASES:
            if names and case.name not in names:
                continue
            case_folder = folder / case.name
            case_folder.mkdir()
            collected = collect(case, case_folder)
            for stale in set(references_of(case)) - set(collected):
                (REFERENCE_DIR / f"{stale}.json").unlink()
                print(f"removed {stale}")
            for name, schema in collected.items():
                print(f"written {write_reference(name, schema).name}")
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    sys.stdout.flush()
    os._exit(0)  # skip the OpenGL teardown at interpreter shutdown (it can crash the process)


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
