"""The CSV of "Export data…" is built column by column, not cell by cell (issue #89).

Before, `plot_data` built a Python list per row and `format_csv` called a cell formatter and a
`csv.writer` per row: 6-9 s for the Saxey map's 10^6 bins, on the GUI thread. The text must stay the
same byte for byte. `_old_format_csv` and `_old_cell` below are the previous writer, frozen; the
tests compare the new text with what they make of the same table's rows (`DataTable.rows`, the
row loop of the previous `plot_data`), on real views and on a table with every kind of value
(NaN, infinities, missing values, flags, integers, extreme floats, species names with separators,
quotes, line breaks).
"""

from __future__ import annotations

import csv
import io
import math
import sys
import time

import numpy as np
import pytest
from test_app import _close_widget
from test_plot_export_views import VIEWS, _app, _dataset, _pump_until_idle

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from lime_apt.app import _plot_data as plot_data_module
from lime_apt.app._plot_data import (
    CSV,
    CSV_EXCEL_DE,
    Series,
    format_csv,
    plot_data,
)

KINDS = [CSV, CSV_EXCEL_DE]


# --- the previous writer, frozen ------------------------------------------------------------------


def _old_plain_cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not math.isfinite(value):
            return ""
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return repr(value)
    return str(value)


def _old_cell(value, decimal_comma: bool = False) -> str:
    text = _old_plain_cell(value)
    if decimal_comma and isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        text = text.replace(".", ",")
    return text


def _old_format_csv(entry, table, kind=CSV) -> str:
    from lime_apt.app._plot_export import format_parameters_text

    meta = plot_data_module.data_metadata(entry, table, kind)  # the format line follows the kind (#118)
    lines = plot_data_module._comment_lines(meta, format_parameters_text)
    meta["Data"]["comment lines"] = len(lines)
    lines = plot_data_module._comment_lines(meta, format_parameters_text)
    excel = kind == CSV_EXCEL_DE
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";" if excel else ",", lineterminator="\n")
    writer.writerow(table.columns)
    for row in table.rows:
        writer.writerow([_old_cell(value, decimal_comma=excel) for value in row])
    return "\n".join(lines) + "\n" + buffer.getvalue()


def _body(text: str) -> str:
    """The text without its comment lines (the time stamp in them may differ by a second)."""
    return "\n".join(line for line in text.split("\n") if not line.startswith("#"))


def _comments(text: str) -> list[str]:
    return [line for line in text.split("\n") if line.startswith("#") and not line.startswith("# exported = ")]


class _Entry:
    """Enough of a plot for the metadata of `format_csv`: none."""


@pytest.fixture
def no_metadata(monkeypatch):
    """`format_csv` with a fixed metadata block, so that a table can be written without a plot."""
    monkeypatch.setattr(plot_data_module, "data_metadata", lambda entry, table, kind=CSV: {"Data": {"rows": table.n_rows, "comment lines": 0}})


# --- a table with every kind of value ------------------------------------------------------------

SPECIES = ["Ga", "Te²⁺", "Ga,Te", 'He"llo"', "a;b", "line\nbreak", "cr\rbreak", " lead", "", "x,y;z\"w"]


@pytest.fixture(autouse=True)
def _quiet_float32_overflow():
    with np.errstate(over="ignore"):
        yield


def _awkward_series() -> list[Series]:
    floats = np.array(
        [0.0, -0.0, 1.0, -1.0, 0.1, 0.1 + 0.2, 1 / 3, 1e15, 1e15 - 1, 999999999999999.9, 1e16, -1e16, 1e22,
         1e-5, 1.5e-7, 123456789.123, -2.5, 5e-324, 1.7976931348623157e308, 2.0**53, 2.0**53 + 2,
         np.nan, np.inf, -np.inf, 100.0, 3.0e10],
        dtype=np.float64,
    )  # fmt: skip
    n = floats.size
    rng = np.random.default_rng(89)
    wide = rng.normal(size=n) * 10.0 ** rng.integers(-12, 20, size=n)
    wide[::7] = np.nan
    first = Series(
        "first, with \"quotes\"",
        "points",
        {
            "x [nm]": floats,
            "y": wide,
            "count": np.arange(n, dtype=np.int64) - 5,
            "small": np.arange(n, dtype=np.uint8),
            "single": floats.astype(np.float32, casting="unsafe"),
            "flag": np.arange(n) % 3 == 0,
            "name": np.array([SPECIES[k % len(SPECIES)] for k in range(n)], dtype=object),
            "fixed": np.array([SPECIES[k % len(SPECIES)] for k in range(n)]),  # a unicode array
            "mixed": np.array([None, 1, 2.5, "t", True, np.nan, np.float64(0.5), np.int32(4)] * 4 + [None, None], dtype=object)[:n],
        },
    )  # fmt: skip
    second = Series("second", "points", {"x [nm]": floats[::-1].copy()[:9], "flag": np.zeros(9, dtype=bool)[:9]})
    third = Series("", "curve", {"y": np.array([1.5, np.nan, 2.0]), "name": np.array(["a", "b", "c"], dtype=object)})
    return [first, second, third]


def _awkward_table():
    from lime_apt.app._plot_data import table_of

    return table_of(_awkward_series(), {"x": "x (nm)", "y": "y"})


@pytest.mark.parametrize("kind", KINDS)
def test_a_table_with_every_kind_of_value_is_written_byte_for_byte_as_before(no_metadata, kind):
    table = _awkward_table()
    assert table.columns[0] == "series" and table.n_rows == 26 + 9 + 3
    new = format_csv(None, table, kind)
    assert new == _old_format_csv_without_entry(table, kind)
    assert ("," in new) and ("true" in new) and ("false" in new) and ("e-" in new or "e+" in new)


def _old_format_csv_without_entry(table, kind) -> str:
    """The previous writer on the fixed metadata of `no_metadata`."""
    return _old_format_csv(None, table, kind)


@pytest.mark.parametrize("kind", KINDS)
def test_a_single_series_has_no_series_column_and_missing_values_are_empty(no_metadata, kind):
    from lime_apt.app._plot_data import table_of

    table = table_of([Series("only", "curve", {"x": np.array([1.5, np.nan, 3.0]), "y": np.array([np.inf, 2.0, 1e-9])})], {})
    assert table.columns == ["x", "y"]
    assert format_csv(None, table, kind) == _old_format_csv(None, table, kind)
    sep = ";" if kind == CSV_EXCEL_DE else ","
    text = format_csv(None, table, kind)
    point = "," if kind == CSV_EXCEL_DE else "."
    expected = ["x" + sep + "y", "1" + point + "5" + sep, sep + "2", "3" + sep + "1e-09"]
    assert text.split("\n")[-5:] == [*expected, ""]


def test_the_german_csv_has_decimal_commas_in_numbers_only(no_metadata):
    from lime_apt.app._plot_data import table_of

    table = table_of(
        [Series("a.b", "points", {"x": np.array([1.5, 2.0]), "label": np.array(["1.5", "c.d"], dtype=object), "k": np.array([1, 2])})],
        {},
    )
    lines = format_csv(None, table, CSV_EXCEL_DE).split("\n")
    assert lines[-3:-1] == ["1,5;1.5;1", "2;c.d;2"]


# --- every view -----------------------------------------------------------------------------------


def _built(module, name, dataset):
    import importlib

    app = _app()
    view = getattr(importlib.import_module(f"lime_apt.app.{module}"), name)()
    view.resize(1400, 1000)
    view.show()
    if hasattr(view, "set_dataset"):
        view.set_dataset(dataset)
    if name == "MultiplicityView":
        view._correction_checkbox.setChecked(True)
        view._split_panel.set_expanded(True)
    _pump_until_idle(app)
    return view


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_every_view_writes_both_csv_kinds_byte_for_byte_as_before(tmp_path, module, name):
    """The text of "Export data…" of every 2D plot, in both variants, against the frozen writer on
    the rows of the same table; the metadata block is compared without its time stamp."""
    from lime_apt.app._plot_export import exportable_plots

    view = _built(module, name, _dataset(tmp_path))
    try:
        compared = 0
        for entry in exportable_plots(view):
            if not entry.has_data:
                continue
            try:
                table = plot_data(entry)
            except ValueError:
                continue  # nothing shown in this mode
            for kind in KINDS:
                new, old = format_csv(entry, table, kind), _old_format_csv(entry, table, kind)
                assert _body(new) == _body(old), (entry.title, kind)
                assert _comments(new) == _comments(old), (entry.title, kind)
                compared += 1
        # no plot data on this dataset; a bare meta analysis has no measurement (its export: its own
        # test, test_meta_analysis_view.py)
        assert compared or name in {"CompositionView", "SpeciesSelectorView", "FieldView", "InterfaceView", "MetaAnalysisView"}
    finally:
        _close_widget(view)


# --- time -----------------------------------------------------------------------------------------

# The Saxey map has 1000 x 1000 bins whatever the data are, so 10^6 rows. Measured on this machine
# (Windows, the synthetic data of this module): the previous code 3.3 s for the standard and 4.2 s
# for the German CSV; now below 1 s. The limit lies between the two with room on both sides.
SAXEY_EXPORT_LIMIT_S = 2.0
# The Linux machine (4 logical processors, issue #129) is slower: the previous code (44b6b1f~1, in a
# worktree) 7.1 s for the standard and 9.2 s for the German CSV, the present one 2.1 to 2.8 s, 3.2 s in a
# full run. The limit lies between the two there; Windows keeps its own.
SAXEY_EXPORT_LIMIT_LINUX_S = 5.0


@pytest.mark.parametrize("kind", KINDS)
def test_the_saxey_export_stays_within_a_generous_time_limit(tmp_path, kind):
    from lime_apt.app._plot_data import export_data
    from lime_apt.app._plot_export import exportable_plots

    view = _built("saxey_view", "SaxeyView", _dataset(tmp_path))
    try:
        entry = exportable_plots(view)[0]
        times = []
        for _ in range(2):  # the better of two: one run may meet a busy machine
            start = time.perf_counter()
            path = export_data(entry, tmp_path / "saxey.csv", kind)
            times.append(time.perf_counter() - start)
        assert path.stat().st_size > 10_000_000  # the full 10^6 rows
        limit = SAXEY_EXPORT_LIMIT_LINUX_S if sys.platform.startswith("linux") else SAXEY_EXPORT_LIMIT_S
        assert min(times) < limit, times
    finally:
        _close_widget(view)
