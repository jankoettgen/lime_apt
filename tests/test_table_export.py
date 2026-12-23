"""CSV export of a table shown in a view (issue #109: the isosurface mode's feature table).

The data export (`_plot_data`, issue #56) reads plots only; a table goes through `export_table`,
which writes the same file: the same two kinds (standard CSV and CSV for Excel with a German
locale), the same `#` metadata above the header (LIME, dataset, range file, the view's
parameters, and a [Data] section with the number of comment lines), the same cells.
"""

from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from lime_apt.app._plot_data import CSV, CSV_EXCEL_DE, export_table, format_table_csv


class _Owner:
    """A stand-in for a view: what `export_table` reads of it."""

    EXPORT_VIEW_TITLE = "Interface analysis"

    def __init__(self, ranges=None):
        from lime_apt.app._shown_result import result_shown

        self._dataset = SimpleNamespace(name="sample.epos", n_ions=1234, ranges=ranges, source=None)
        result_shown(self)  # the table shows a result of this dataset (issue #137)


def _columns():
    return {
        "feature": np.array([1, 2, 3]),
        "volume [nm³]": np.array([16.0, 8.5, np.nan]),
        "touches edge": np.array([True, False, True]),
        "note": np.array(["a, b", 'quo"te', "plain"], dtype=object),
    }


def test_table_csv_has_the_metadata_header_and_the_columns():

    parameters = {"Mode": "Isosurface", "Threshold": 0.5}
    text = format_table_csv(_Owner(), "Features", _columns(), parameters)
    lines = text.splitlines()
    comments = [line for line in lines if line.startswith("#")]
    assert comments[0] == "# LIME table data"
    assert "# [Table]" in comments and "# title = Features" in comments and "# view = Interface analysis" in comments
    assert "# [Dataset]" in comments and "# name = sample.epos" in comments and "# ions = 1234" in comments
    assert "# [Range file]" in comments and "# name = none" in comments
    assert "# [Parameters]" in comments and "# Mode = Isosurface" in comments and "# Threshold = 0.5" in comments
    assert "# rows = 3" in comments
    assert f"# comment lines = {len(comments)}" in comments
    header = lines[len(comments)]
    assert header == "feature,volume [nm³],touches edge,note"
    assert lines[len(comments) + 1 :] == ["1,16,true,\"a, b\"", '2,8.5,false,"quo""te"', "3,,true,plain"]
    import csv

    rows = list(csv.reader(io.StringIO("\n".join(lines[len(comments) :]))))
    assert rows[1:] == [["1", "16", "true", "a, b"], ["2", "8.5", "false", 'quo"te'], ["3", "", "true", "plain"]]


def test_table_csv_for_excel_uses_semicolons_and_decimal_commas(tmp_path):
    path = export_table(_Owner(), "Features", _columns(), {}, tmp_path / "features.txt", CSV_EXCEL_DE)
    assert path.suffix == ".csv"
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # the byte order mark Excel needs
    text = raw.decode("utf-8-sig")
    body = [line for line in text.splitlines() if not line.startswith("#")]
    assert body[0] == "feature;volume [nm³];touches edge;note"
    assert body[2] == "2;8,5;false;\"quo\"\"te\""


def test_table_csv_standard_file_is_utf8_without_bom(tmp_path):
    path = export_table(_Owner(), "Features", _columns(), {}, tmp_path / "features.csv", CSV)
    assert not path.read_bytes().startswith(b"\xef\xbb\xbf")


def test_table_export_refuses_columns_of_different_length(tmp_path):
    columns = _columns()
    columns["feature"] = np.array([1, 2])
    with pytest.raises(ValueError):
        export_table(_Owner(), "Features", columns, {}, tmp_path / "x.csv")


# Issue #118 (step 2d, the exports run for the user guide): the German file said in its own
# metadata that it is comma-separated with a decimal point.
FORMAT_LINES = {
    CSV: "# format = CSV (UTF-8, comma, point as decimal separator; empty field: no value)",
    CSV_EXCEL_DE: "# format = CSV for Excel (German locale) (UTF-8 with byte order mark, semicolon, comma as decimal separator; empty field: no value)",
}


@pytest.mark.parametrize("kind", [CSV, CSV_EXCEL_DE])
def test_the_format_line_of_a_table_says_how_the_file_is_written(kind):
    lines = format_table_csv(_Owner(), "Features", _columns(), {}, kind).splitlines()
    assert FORMAT_LINES[kind] in lines
    assert sum(line.startswith("# format = ") for line in lines) == 1


@pytest.mark.parametrize("kind", [CSV, CSV_EXCEL_DE])
def test_the_format_line_of_a_plots_data_says_how_the_file_is_written(monkeypatch, kind):
    from lime_apt.app import _plot_export
    from lime_apt.app._plot_data import Series, format_csv, table_of

    monkeypatch.setattr(_plot_export, "plot_metadata", lambda entry, settings: {"Plot": {"plot": "test"}})
    table = table_of([Series("", "curve", {"x": np.array([1.0, 2.5]), "y": np.array([3.0, 4.0])})], {"x": "x", "y": "y"})
    lines = format_csv(None, table, kind).splitlines()
    assert FORMAT_LINES[kind] in lines
    assert sum(line.startswith("# format = ") for line in lines) == 1
