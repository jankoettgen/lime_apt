"""Issue #142: the naming rules of the export columns and keys (user guide, appendix C).

Checked on the frozen references of `tests/reference/export_schema/` -- which
`tests/test_export_schema.py` holds to what the views write -- and on the comment lines of a PLY
surface. The settings remembered before the renaming load unchanged.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from export_schema import REFERENCE_DIR

REFERENCE = Path(__file__).resolve().parent / "reference"
UNITS = r"(?:ns|nm|mm|Da|pJ|kHz|K|V/nm|%|percent|deg)"
# The parts of a reference that are names of LIME's: columns and the keys that describe settings.
KEY_PARTS = ("Parameters", "Export", "Data", "Table", "Dataset", "Range file", "LIME")


def _names() -> list[tuple[str, str, str]]:
    """(reference, "column" or the section of the key, name)."""
    out = []
    for path in sorted(REFERENCE_DIR.glob("*.json")):
        schema = json.loads(path.read_text(encoding="utf-8"))
        for part in ("picture", "data", "table"):
            for section, names in schema.get(part, {}).items():
                if section == "columns":
                    out += [(path.stem, "column", name) for name in names]
                elif section in KEY_PARTS:
                    out += [(path.stem, section, name) for name in names]
    return out


def _outside_brackets(name: str) -> str:
    return re.sub(r"\[[^\]]*\]", "", name).strip()


def _offending(pattern: str, *, outside: bool = False, flags: int = 0) -> list[str]:
    found = {f"{ref}: {name}" for ref, _, name in _names() if re.search(pattern, _outside_brackets(name) if outside else name, flags)}
    return sorted(found)


@pytest.mark.parametrize(
    "pattern",
    [
        rf"_{UNITS}(?![A-Za-z])",  # a word ending, `pixel_size_nm`
        rf"\({UNITS}\)",  # a unit in parentheses
        rf"\s{UNITS}$",  # a unit without brackets, `bin width ns`
    ],
    ids=["word ending", "parentheses", "no brackets"],
)
def test_a_unit_stands_in_square_brackets(pattern):
    assert not _offending(pattern, outside=True, flags=re.IGNORECASE)


def test_the_axes_are_written_with_a_hyphen():
    assert not _offending(r"\b[xy] axis\b")


def test_no_abbreviations_in_names():
    assert not _offending(r"\b([Mm]in|[Mm]ax)\b\.?(?!\w)|\bdiff\b|\bLog color\b|\bn blocks\b")


def test_counts_name_what_is_counted():
    assert not _offending(r"\[counts\]")


def test_a_quantity_has_the_same_unit_everywhere():
    """A name that carries a unit somewhere is nowhere written without one (the generic columns,
    whose quantity the plot gives, excepted)."""
    generic = {"x", "y", "value", "error", "x_low", "x_high", "y_low", "y_high", "x error", "y error"}
    # The pair correlation's y bounds: g(r) has no unit, the densities of the other mode 1/mm.
    generic |= {"y-axis from", "y-axis to"}
    names = {name for _, _, name in _names()}
    with_unit = {_outside_brackets(name) for name in names if name.endswith("]")}
    assert not sorted(name for name in names if name in with_unit - generic)


def test_a_pme_or_pmi_column_says_whether_it_is_a_fraction_or_a_percentage():
    bad = {f"{ref}: {name}" for ref, section, name in _names()
           if section == "column" and re.search(r"\b(PME|PMI)\b|composition", name, re.IGNORECASE)
           and not re.search(r"fraction|\[%\]", name)}  # fmt: skip
    assert not sorted(bad)
    keys = {name for _, section, name in _names() if section == "Parameters"}
    assert not {name for name in keys if re.fullmatch(r"(PME|PMI)( per \w+)?", name)}


def test_the_meta_analysis_tables_use_words():
    bad = {f"{ref}: {name}" for ref, section, name in _names() if "table_" in ref and section == "column" and "_" in name}
    assert not sorted(bad)


@pytest.mark.parametrize(
    "reference, columns",
    [
        ("PulseStatisticsView__Pulse_gap_histogram", ["x_low [pulses]", "x_high [pulses]", "y [events]"]),
        ("SaxeyView__Saxey_histogram", ["value [pairs]"]),
        ("DeadTimeView__Dead_time_histogram", ["value [pairs]"]),
        ("CorrelationsView__2D_histogram", ["value [ions]"]),
        ("CorrelationsView__PME_profile__PME_profile", ["PME fraction"]),
        ("MassSpectrumView__Mass_spectrum", ["y [ions]"]),
        ("MetaAnalysisView__Meta_analysis", ["x [V/nm]", "y [%]", "x error [V/nm]", "y error [%]"]),
    ],
)
def test_the_columns_with_a_unit_name_it(reference, columns):
    written = json.loads((REFERENCE_DIR / f"{reference}.json").read_text(encoding="utf-8"))["data"]["columns"]
    assert set(columns) <= set(written), written


def test_the_comment_lines_of_a_ply_surface_are_ascii(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    from test_app import _close_widget
    from test_interface_isosurface import _iso_view

    view = _iso_view()
    try:
        monkeypatch.setattr(view, "plot_parameters", lambda: {"Field": "θ φ ° ε → − nm³ –"})
        lines = view._surface_comments([1])
    finally:
        _close_widget(view)
    assert all(line.isascii() for line in lines), lines
    assert "Field = theta phi deg epsilon -> - nm^3 -" in lines


# Settings a later change replaced by a new key on loading: the old key, the new one and its value.
# Issue #148: "Proxigram quantity" became a selection of several; "concentration" is the target
# species' ion (Al, the first species of the test dataset; the profile stores no target species).
MIGRATED = {
    "view_settings/v1/InterfaceView/proxigram_quantity": (
        "proxigram_quantities",
        {"pme": False, "ions": ["Al"], "elements": []},
    ),
}


def test_the_settings_stored_before_the_renaming_load_unchanged(tmp_path):
    """A profile written by the code before issue #142, every remembered setting changed: each view
    shows the stored values, no key is dropped (but those `MIGRATED` replaces), and the export dialog's
    settings are read."""
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    import test_view_settings as tv
    from test_app import _close_widget

    from lime_apt.app._plot_export import ExportSettings
    from lime_apt.app._settings_common import make_settings

    profile = json.loads((REFERENCE / "settings_profile_before_issue142.json").read_text(encoding="utf-8"))
    settings = make_settings()
    for key, value in profile.items():
        settings.setValue(key, value)
    settings.sync()
    dataset = tv._dataset(tmp_path)
    checked = 0
    for module, name in tv.VIEWS:
        view = tv._built(dataset, module, name)
        try:
            tv._pump_until_idle(tv._app())
            prefix = f"view_settings/v1/{name}/"
            for key, value in profile.items():
                if key.startswith(prefix):
                    name_in_view, expected = MIGRATED.get(key, (key.removeprefix(prefix), json.loads(value)))
                    assert view._view_settings.value(name_in_view) == expected, key
                    checked += 1
        finally:
            _close_widget(view)
    assert checked == sum(key.startswith("view_settings/") for key in profile) > 100
    stored = make_settings()
    assert set(profile) - set(MIGRATED) <= set(stored.allKeys())
    assert not set(MIGRATED) & set(stored.allKeys())  # replaced by their new key ...
    assert {f"view_settings/v1/{key.split('/')[2]}/{new}" for key, (new, _) in MIGRATED.items()} <= set(stored.allKeys())
    export = ExportSettings.load()
    assert (export.width_mm, export.dpi, export.legend, export.write_metadata_file) == (88.0, 150, False, True)
