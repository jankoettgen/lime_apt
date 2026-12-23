"""Issue #138: the metadata file beside an exported picture is optional and off by default.

Only the plot export ever wrote a file beside the export (`<name>.txt`, 2D and 3D plots alike);
the data and table exports keep their metadata in the CSV's comment lines and the PLY in its
header, with no file beside them, before and after. What a picture embeds (PNG text chunk, SVG
`<metadata>`, PDF document information) is complete either way: the metadata file is a copy of it.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest
from test_app import _close_widget
from test_plot_export import (
    SVG_NS,
    _dataset_with_source,
    _make_view,
    _png_text_chunks,
    _settings,
)

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

SECTIONS = ("[LIME]", "[Plot]", "[Dataset]", "[Range file]", "[Parameters]", "[Export]")


def _view_with_dataset(tmp_path):
    from lime_apt.app._shown_result import result_shown

    view = _make_view()
    view._dataset, _rrng = _dataset_with_source(tmp_path)
    result_shown(view)
    return view


def _embedded_text(path) -> str:
    from PySide6.QtPdf import QPdfDocument

    from lime_apt.app._plot_export import PNG_KEYWORD

    data = path.read_bytes()
    if path.suffix == ".png":
        return _png_text_chunks(data)[PNG_KEYWORD]
    if path.suffix == ".svg":
        return ET.fromstring(data).find(f"{SVG_NS}metadata").text
    document = QPdfDocument()
    try:
        assert document.load(str(path)) == QPdfDocument.Error.None_
        return document.metaData(QPdfDocument.MetaDataField.Subject).replace("\r\n", "\n")
    finally:
        document.close()


def test_the_metadata_file_is_off_by_default():
    from lime_apt.app._plot_export import ExportSettings

    assert ExportSettings().write_metadata_file is False
    assert ExportSettings.load().write_metadata_file is False


@pytest.mark.parametrize("fmt", ["png", "svg", "pdf"])
def test_by_default_only_the_picture_is_written_and_it_embeds_the_complete_metadata(tmp_path, fmt):
    from lime_apt.app._plot_export import ExportSettings, export_plot

    view = _view_with_dataset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    try:
        defaults = ExportSettings()
        written = export_plot(view.entry, out / "plot", _settings(fmt=fmt, write_metadata_file=defaults.write_metadata_file))
        assert [p.name for p in written] == [f"plot.{fmt}"]
        assert sorted(p.name for p in out.iterdir()) == [f"plot.{fmt}"]
        text = _embedded_text(written[0])
        for section in SECTIONS:
            assert section in text, section
        for line in ("name = sample.epos", "name = sample.rrng", "Bin width [Da] = 0.1", "metadata file = off"):
            assert line in text.splitlines(), line
    finally:
        _close_widget(view)


@pytest.mark.parametrize("fmt", ["png", "svg", "pdf"])
def test_with_the_box_ticked_the_metadata_file_is_written_as_before(tmp_path, fmt):
    from lime_apt.app._plot_export import export_plot

    view = _view_with_dataset(tmp_path)
    try:
        written = export_plot(view.entry, tmp_path / "plot", _settings(fmt=fmt, write_metadata_file=True))
        assert [p.name for p in written] == [f"plot.{fmt}", "plot.txt"]
        beside = written[1].read_text(encoding="utf-8")
        assert beside == _embedded_text(written[0]).replace("\r\n", "\n")
        assert "metadata file = on" in beside.splitlines()
    finally:
        _close_widget(view)


def test_the_dialog_has_the_box_off_by_default_and_remembers_it(tmp_path, monkeypatch):
    """The check box "Write metadata file", unticked at first; ticked and exported, it is ticked
    in the next dialog and the export writes the file; unticked again, it stays unticked."""
    from PySide6.QtWidgets import QFileDialog

    from lime_apt.app._plot_export import ExportSettings
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    target = {"path": tmp_path / "first.png"}
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(target["path"]), ""))
    view = _make_view()
    dialogs = []
    try:
        first = PlotExportDialog(view.entry, view)
        dialogs.append(first)
        box = first._metadata_check
        assert box.text() == "Write metadata file" and not box.isChecked()
        for place in ("PNG", "SVG", "<metadata>", "PDF", "CSV"):
            assert place in box.toolTip(), place
        first._on_export()
        assert [p.name for p in first.exported] == ["first.png"]

        second = PlotExportDialog(view.entry, view)
        dialogs.append(second)
        assert not second._metadata_check.isChecked()
        second._metadata_check.setChecked(True)
        target["path"] = tmp_path / "second.png"
        second._on_export()
        assert [p.name for p in second.exported] == ["second.png", "second.txt"]
        assert ExportSettings.load().write_metadata_file is True

        third = PlotExportDialog(view.entry, view)
        dialogs.append(third)
        assert third._metadata_check.isChecked()
        third._metadata_check.setChecked(False)
        target["path"] = tmp_path / "third.png"
        third._on_export()
        assert [p.name for p in third.exported] == ["third.png"]
        assert ExportSettings.load().write_metadata_file is False
    finally:
        for dialog in dialogs:
            _close_widget(dialog)
        _close_widget(view)


def test_the_old_always_saved_choice_does_not_switch_the_file_on():
    """Every export before #138 saved `plot_export/write_parameters_file = true` (the old default):
    that stored value does not stand for a choice and is not taken over."""
    from lime_apt.app._plot_export import ExportSettings
    from lime_apt.app._settings_common import make_settings

    make_settings().setValue("plot_export/write_parameters_file", True)
    assert ExportSettings.load().write_metadata_file is False


def test_the_data_and_table_exports_write_no_file_beside_them(tmp_path):
    """Unchanged by #138: their metadata are the CSV's comment lines."""
    from lime_apt.app._plot_data import CSV, CSV_EXCEL_DE, export_data, export_table
    from lime_apt.app._plot_export import ExportSettings

    ExportSettings(write_metadata_file=True).save()  # whatever the picture export's choice
    view = _view_with_dataset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    try:
        export_data(view.entry, out / "data.csv", CSV)
        export_data(view.entry, out / "data_de.csv", CSV_EXCEL_DE)
        export_table(view, "Features", {"a": [1, 2]}, {}, out / "table.csv")
        assert sorted(p.name for p in out.iterdir()) == ["data.csv", "data_de.csv", "table.csv"]
    finally:
        _close_widget(view)
