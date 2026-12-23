"""The decimal point as the app's decimal separator, whatever the system language (issue #112).

Every GUI test here runs under a **German system locale** (`german_locale`: `QLocale.setDefault`
to de_DE, as a German Windows has it), so that it shows the problem on any machine:

* number fields show a decimal point; a typed or pasted comma is read as the point;
* no field reads a comma (or a point) as a thousands separator;
* numbers in messages and status lines group thousands with a narrow no-break space, tables and
  fields not at all, so that a comma never stands next to a point in one screen;
* the default CSV export has the point, the Excel variant stays available.

The counter-check against the old state is in the report of the issue (git worktree).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

SRC = Path(__file__).resolve().parents[1] / "src" / "lime_apt"
NARROW = " "
# A comma between two digits: in the app's texts the decimal separator is the point, so this can
# only be a thousands separator.
GROUPED = re.compile(r"\d,\d")


@pytest.fixture
def german_locale():
    """The default locale of the process is German (Germany) while the test runs, as on a German
    Windows; restored afterwards."""
    from PySide6.QtCore import QLocale

    previous = QLocale()
    QLocale.setDefault(QLocale(QLocale.Language.German, QLocale.Country.Germany))
    assert QLocale().decimalPoint() == ","  # the premise of every test below
    try:
        yield
    finally:
        QLocale.setDefault(previous)


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


# -- the views whose number fields are checked ----------------------------------------------------

_VIEWS = [
    ("interface_view", "InterfaceView"),
    ("multiplicity_view", "MultiplicityView"),
    ("saxey_view", "SaxeyView"),
    ("field_view", "FieldView"),
    ("detector_view", "DeadTimeView"),
    ("detector_view", "PairCorrelationView"),
    ("mass_spectrum_view", "MassSpectrumView"),
    ("correlations_view", "CorrelationsView"),
    ("succession_view", "SuccessionView"),
    ("coevaporation_view", "CoevaporationView"),
    ("pme_volume_view", "PmeVolumeView"),
]


def _build(module, name):
    import importlib

    return getattr(importlib.import_module(f"lime_apt.app.{module}"), name)()


def _spins(view):
    from PySide6.QtWidgets import QAbstractSpinBox, QDoubleSpinBox, QSpinBox

    found = view.findChildren(QAbstractSpinBox)
    return ([s for s in found if isinstance(s, QDoubleSpinBox)], [s for s in found if isinstance(s, QSpinBox)])


def _type(spin, text):
    """Type `text` into `spin` key by key, replacing what is there, and let it interpret it."""
    from PySide6.QtTest import QTest

    edit = spin.lineEdit()
    spin.setFocus()
    edit.selectAll()
    QTest.keyClicks(edit, text)
    spin.interpretText()


def _paste(spin, text):
    """Paste `text` over what is in `spin`, without the system clipboard (which another process can
    hold locked on Windows for minutes): `QLineEdit.insert` puts the whole text in at once and goes
    through the same `validate`/`fixup` of the spin box as `paste()` does. `test_the_real_clipboard_...`
    below takes the clipboard itself."""
    edit = spin.lineEdit()
    edit.selectAll()
    edit.insert(text)
    spin.interpretText()


def _base(spin):
    """The lower end of `spin`'s range, or 0 where that is unlimited in practice."""
    return spin.minimum() if spin.minimum() > -1e6 else 0.0


def _target(spin):
    """A value of `spin` with one decimal, its base + 0.5 -- or None where the range or the
    decimals do not allow one."""
    base = _base(spin)
    if spin.decimals() < 1 or base + 0.5 > spin.maximum() or base + 0.5 < spin.minimum():
        return None
    return round(base + 0.5, 1)


@pytest.mark.parametrize(("module", "name"), _VIEWS)
def test_number_fields_show_a_decimal_point_under_a_german_locale(german_locale, module, name):
    from test_app import _close_widget

    _app()
    view = _build(module, name)
    try:
        doubles, integers = _spins(view)
        assert doubles, f"{name} has no decimal field -- the list above is out of date"
        for spin in doubles + integers:
            spin.setValue(spin.minimum() if spin.specialValueText() else spin.value())
            text = spin.text()
            assert "," not in text, f"{name}: {spin.toolTip()[:40]!r} shows {text!r}"
            if not (spin.specialValueText() and text == spin.specialValueText()):
                number = text.removeprefix(spin.prefix()).removesuffix(spin.suffix()).strip()
                assert float(number) == pytest.approx(spin.value()), f"{name}: {text!r} is not {spin.value()} as a plain number"
        for spin in doubles:
            target = _target(spin)
            if target is None:
                continue
            spin.setValue(target)
            assert f"{target:.{spin.decimals()}f}" in spin.text() and "," not in spin.text()
    finally:
        _close_widget(view)


@pytest.mark.parametrize(("module", "name"), [v for v in _VIEWS if v[1] != "CorrelationsView"])  # whole numbers only
def test_a_comma_typed_or_pasted_is_read_as_the_decimal_point(german_locale, module, name):
    """Pasting "x,5" gives the value of pasting "x.5"; typing a comma gives what typing a point gives
    (some fields do not take a typed number whatever the separator: typing the leading "0" of a field
    whose minimum is 0.01 jumps to the minimum, also in the old state -- so typing is compared
    between comma and point, pasting is compared with the value)."""
    from test_app import _close_widget

    _app()
    view = _build(module, name)
    try:
        pasted = 0
        for spin in _spins(view)[0]:
            target = _target(spin)
            if target is None:
                continue
            point, comma = f"{target:.1f}", f"{target:.1f}".replace(".", ",")
            values = {}
            for key, write, text in (("tp", _type, point), ("tc", _type, comma), ("pp", _paste, point), ("pc", _paste, comma)):
                spin.setValue(_base(spin))
                write(spin, text)
                values[key] = spin.value()
            assert values["tp"] == values["tc"], f"{name} {spin.toolTip()[:40]!r}: typed {values}"
            assert values["pp"] == values["pc"] == pytest.approx(target), f"{name} {spin.toolTip()[:40]!r}: pasted {values}"
            pasted += 1
        assert pasted, f"{name} has no decimal field with room for x.5"
    finally:
        _close_widget(view)


def _first_int_spin_with_room(view):
    for spin in _spins(view)[1]:
        if spin.maximum() >= 1000 and spin.minimum() <= 1:
            return spin
    return None


# The views with a whole-number field that reaches 1000 (the others have none to check).
_VIEWS_WITH_BIG_INTEGER_FIELDS = [v for v in _VIEWS if v[1] in {"InterfaceView", "MultiplicityView", "DeadTimeView", "PairCorrelationView", "CorrelationsView", "SuccessionView", "PmeVolumeView"}]


@pytest.mark.parametrize(("module", "name"), _VIEWS_WITH_BIG_INTEGER_FIELDS)
def test_no_integer_field_reads_a_separator_as_a_thousands_separator(german_locale, module, name):
    """"1,000" or "1.000" pasted into a whole-number field is rejected, not read as 1000 (nor 1);
    a comma or a point typed changes nothing."""
    from test_app import _close_widget

    _app()
    view = _build(module, name)
    try:
        spins = [s for s in _spins(view)[1] if s.maximum() >= 1000]
        assert spins, f"{name} has no whole-number field that reaches 1000 -- the list above is out of date"
        for spin in spins:
            start = max(spin.minimum(), 2)
            for text in ("1,000", "1.000", "1,5", "1.5"):
                spin.setValue(start)
                _paste(spin, text)
                assert spin.value() == start, f"{name}: {text!r} pasted gave {spin.value()}"
            spin.setValue(start)
            edit = spin.lineEdit()
            edit.setCursorPosition(len(edit.text()))
            before = edit.text()
            from PySide6.QtTest import QTest

            QTest.keyClicks(edit, ",")
            QTest.keyClicks(edit, ".")
            assert edit.text() == before, f"{name}: a separator typed gave {edit.text()!r}"
            spin.interpretText()
            assert spin.value() == start
    finally:
        _close_widget(view)


def test_a_typed_comma_gives_the_value_of_a_typed_point(german_locale):
    """Key by key, in a field that takes typed numbers (the threshold of the interface view)."""
    from test_app import _close_widget

    from lime_apt.app.interface_view import InterfaceView

    _app()
    view = InterfaceView()
    try:
        spin = view._threshold_spin
        for text in ("0.75", "0,75"):
            spin.setValue(spin.minimum())
            _type(spin, text)
            assert spin.value() == pytest.approx(0.75), text
            assert "," not in spin.text()
    finally:
        _close_widget(view)


def test_a_decimal_field_does_not_read_a_comma_as_a_thousands_separator(german_locale):
    """"1,000" in a decimal field is 1, not 1000 (and "1.000" is 1 too)."""
    from test_app import _close_widget

    from lime_apt.app.interface_view import InterfaceView

    _app()
    view = InterfaceView()
    try:
        spin = view._threshold_spin
        for text in ("1,000", "1.000", "0,500", "0.500"):
            spin.setValue(spin.minimum())
            _paste(spin, text)
            assert spin.value() == pytest.approx(float(text.replace(",", "."))), text
    finally:
        _close_widget(view)


def test_the_real_clipboard_gives_the_same_value_as_the_inserted_text(german_locale):
    """The one test that goes through `QApplication.clipboard()` and `paste()`; skipped with a reason
    if the clipboard is locked or does not give the text back (as in `test_about.py`)."""
    from test_about import _require_clipboard
    from test_app import _close_widget

    from lime_apt.app.interface_view import InterfaceView

    _require_clipboard()
    app = _app()
    app.clipboard().setText("0,75")
    if app.clipboard().text() != "0,75":
        pytest.skip("Windows clipboard is locked by another process")
    view = InterfaceView()
    try:
        spin = view._threshold_spin
        spin.setValue(spin.minimum())
        edit = spin.lineEdit()
        edit.selectAll()
        edit.paste()
        spin.interpretText()
        assert spin.value() == pytest.approx(0.75)
    finally:
        _close_widget(view)


def test_every_number_field_of_the_app_is_one_of_the_app_s_own_classes(german_locale):
    """No `QSpinBox` / `QDoubleSpinBox` of Qt itself in the app (it would show the system's
    decimal comma and read a typed comma as Qt does): none is constructed outside
    `_number_fields`, and none is found in the views."""
    from test_app import _close_widget

    from lime_apt.app._number_fields import DoubleSpinBox, SpinBox

    offenders = []
    for path in sorted((SRC / "app").glob("*.py")):
        if path.name == "_number_fields.py":
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"(?<![A-Za-z_.])Q(Double)?SpinBox\(", line) and not line.lstrip().startswith(("#", '"', "'")):
                offenders.append(f"{path.name}:{number}: {line.strip()}")
    assert not offenders, "\n".join(offenders)
    _app()
    for module, name in _VIEWS:
        view = _build(module, name)
        try:
            for spin in [*_spins(view)[0], *_spins(view)[1]]:
                assert isinstance(spin, (DoubleSpinBox, SpinBox)), f"{name}: {type(spin).__name__}"
        finally:
            _close_widget(view)


def test_the_app_start_sets_the_number_locale_before_it_builds_the_window():
    """`main()` installs the number locale (decimal point) once, before the first widget: a text
    check of the order, `main()` itself opens the window and does not return."""
    import inspect

    from lime_apt.app import main as main_module

    source = inspect.getsource(main_module.main)
    assert "install_number_locale" in source
    assert source.index("install_number_locale") < source.index("MainWindow()")
    assert source.index("install_number_locale") < source.index("run_self_test")


def test_installing_the_number_locale_gives_every_default_construction_a_decimal_point(german_locale):
    from PySide6.QtCore import QLocale

    from lime_apt.app._number_fields import install_number_locale

    install_number_locale()
    assert QLocale().decimalPoint() == "."
    assert QLocale().toString(1234.5, "f", 1) == "1234.5"  # no group separator either


# -- thousands in messages and tables ---------------------------------------------------------------


def test_scan_no_comma_thousands_format_is_left_in_the_source():
    """`{x:,}` / `",.0f"` write a comma between digit groups, beside a decimal point: all numbers go
    through `lime_apt.core.number_format.format_number`, which chooses the separator by one rule."""
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        if path.name == "number_format.py":
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\{[^{}]*:[^{}]*,[^{}]*\}", line) and re.search(r":[^{}\[\]]*,(\.\d+)?[df]?\}", line):
                offenders.append(f"{path.relative_to(SRC)}:{number}: {line.strip()[:110]}")
            if re.search(r"[\"']\+?,\.\d+f[\"']", line):
                offenders.append(f"{path.relative_to(SRC)}:{number}: {line.strip()[:110]}")
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize(
    ("value", "decimals", "grouped", "expected"),
    [
        (1234567, 0, True, f"1{NARROW}234{NARROW}567"),
        (1234567, 0, False, "1234567"),
        (999, 0, True, "999"),
        (1000, 0, True, f"1{NARROW}000"),
        (-12345, 0, True, f"-12{NARROW}345"),
        (1234.5, 1, True, f"1{NARROW}234.5"),
        (1234.5, 1, False, "1234.5"),
        (1234.5, 0, False, "1234"),  # round half to even, as `:.0f` always did
        (np.int64(2547472), 0, True, f"2{NARROW}547{NARROW}472"),
        (np.float64(1596.4), 0, False, "1596"),
        (2**60 + 1, 0, False, str(2**60 + 1)),  # an integer is not squeezed through a float
        (0.00034, 5, True, "0.00034"),
    ],
)
def test_format_number(value, decimals, grouped, expected):
    from lime_apt.core.number_format import format_number

    assert format_number(value, decimals, grouped=grouped) == expected


def test_the_epos_messages_group_with_a_narrow_space(tmp_path):
    """The messages of #105 (inconsistent file, wrong size): digit groups by a narrow space."""
    from lime_apt.io.epos import EposFormatError, _inconsistent_message, read_epos

    text = _inconsistent_message(1234567, 7654321)
    assert f"1{NARROW}234{NARROW}567" in text and f"7{NARROW}654{NARROW}321" in text
    assert not GROUPED.search(text)
    path = tmp_path / "odd.epos"
    path.write_bytes(bytes(44 * 25 + 5))
    with pytest.raises(EposFormatError) as caught:
        read_epos(path)
    assert f"1{NARROW}105 bytes" in str(caught.value) and not GROUPED.search(str(caught.value))


def _iso_view_with_features(tmp_path):
    import test_interface_isosurface as iso

    app = _app()
    view = iso._iso_view()
    view.set_dataset(iso._dataset(tmp_path, iso._two_spheres()))
    iso._wait(app, lambda: iso._iso_idle(view), what="the features")
    return view


def test_interface_tables_have_no_separator_and_its_texts_a_narrow_space(german_locale, tmp_path):
    """The feature table (cells: whole numbers, no separator) and the line above it (counts with a
    narrow space): no `1,234` beside `1.5` on one screen, whatever the system language."""
    from PySide6.QtWidgets import QLabel
    from test_app import _close_widget

    view = _iso_view_with_features(tmp_path)
    try:
        table = view._feature_table
        cells = [table.item(r, c).text() for r in range(table.rowCount()) for c in range(table.columnCount()) if table.item(r, c)]
        assert cells
        for cell in cells:
            assert not GROUPED.search(cell) and NARROW not in cell, cell
        voxels = table.item(0, 1).text()
        assert voxels.isdigit(), voxels
        labels = [w.text() for w in view.findChildren(QLabel) if "Voxels that count" in w.text()]
        assert labels, "the feature line is not found"
        assert re.search(rf"\d{NARROW}\d{{3}}", labels[0]), labels[0]  # 11 430 of the specimen's 15 624
        assert not GROUPED.search(labels[0]), labels[0]
    finally:
        _close_widget(view)


def test_the_multiplicity_table_has_no_group_separator(german_locale):
    from test_app import _close_widget

    from lime_apt.analysis.multiplicity import MultiplicityStatistics
    from lime_apt.app.multiplicity_view import MultiplicityView

    app = _app()
    view = MultiplicityView()
    try:
        m = np.arange(1, 4)
        events = np.array([2547472, 317088, 16917])
        ions = m * events
        stats = MultiplicityStatistics(
            multiplicities=m, n_ions=int(ions.sum()), n_events=int(events.sum()),
            ion_counts=ions, ion_counts_err=m * np.sqrt(events), ion_fraction=ions / ions.sum(),
            event_counts=events, event_counts_err=np.sqrt(events),
            event_fraction=events / events.sum(), pme=0.2127, pme_err=0.0003,
        )  # fmt: skip
        view._on_result(stats)
        app.processEvents()
        assert view._table.item(0, 1).text() == "2547472 ± 1596"
    finally:
        _close_widget(view)


# -- the export ---------------------------------------------------------------------------------------


def _mass_spectrum_entry(tmp_path):
    from test_plot_data import _built, _dataset

    from lime_apt.app._plot_export import exportable_plots

    view = _built("mass_spectrum_view", "MassSpectrumView", _dataset(tmp_path))
    return view, exportable_plots(view)[0]


def _cells(text, delimiter):
    import csv

    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    return [row for row in csv.reader(lines, delimiter=delimiter)][1:]  # without the header


def test_the_default_csv_has_the_point_and_the_excel_variant_the_comma(german_locale, tmp_path):
    from test_app import _close_widget

    from lime_apt.app._plot_data import CSV, CSV_EXCEL_DE, export_data

    view, entry = _mass_spectrum_entry(tmp_path)
    try:
        standard = export_data(entry, tmp_path / "standard.csv", CSV).read_text(encoding="utf-8")
        excel = export_data(entry, tmp_path / "excel.csv", CSV_EXCEL_DE).read_text(encoding="utf-8-sig")
        standard_cells = [c for row in _cells(standard, ",") for c in row]
        excel_cells = [c for row in _cells(excel, ";") for c in row]
        assert any(re.fullmatch(r"-?\d+\.\d+(e[+-]?\d+)?", c) for c in standard_cells)
        assert not any("," in c for c in standard_cells)
        assert any(re.fullmatch(r"-?\d+,\d+(e[+-]?\d+)?", c) for c in excel_cells)
        assert not any(re.fullmatch(r"-?\d+\.\d+", c) for c in excel_cells)
        # the same numbers: only the separator differs
        assert [c.replace(".", ",") for c in standard_cells] == excel_cells
    finally:
        _close_widget(view)


def test_the_save_dialog_preselects_the_standard_csv_under_a_german_locale(german_locale, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from test_app import _close_widget

    from lime_apt.app._plot_data import CSV, FILE_TYPES

    view, entry = _mass_spectrum_entry(tmp_path)
    asked = []

    def save_name(_parent, _caption, _start, filters, selected):
        asked.append((filters, selected))
        return str(tmp_path / "chosen.csv"), selected

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(save_name))
    try:
        entry.open_data_export()
        ((_filters, selected),) = asked
        assert selected == FILE_TYPES[CSV]
        cells = [c for row in _cells((tmp_path / "chosen.csv").read_text(encoding="utf-8"), ",") for c in row]
        assert any(re.fullmatch(r"-?\d+\.\d+(e[+-]?\d+)?", c) for c in cells)  # a point, comma-separated
    finally:
        _close_widget(view)
