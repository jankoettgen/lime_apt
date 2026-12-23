"""Issue #139: every export states the version of the export format it follows, the PLY surface
records what the other exports record, an empty surface is not written, and the log of a start that
failed before Qt names the LIME version and commit.

The frozen column names and keys of every export are checked in `tests/test_export_schema.py`.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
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

FORMAT_LINE = "export format = 2"


def _lime_section(lines: list[str]) -> list[str]:
    """The lines of the [LIME] section (without a leading `# ` of a CSV comment)."""
    lines = [line.removeprefix("# ") for line in lines]
    start = lines.index("[LIME]") + 1
    end = next((k for k in range(start, len(lines)) if lines[k].startswith("[") or not lines[k].strip("#").strip()), len(lines))
    return lines[start:end]


def test_the_export_format_is_defined_once_and_is_2():
    from lime_apt.app import _plot_export

    assert _plot_export.EXPORT_FORMAT == 2  # 2 since #148: y range of a concentration in at.%


def _view_with_dataset(tmp_path):
    from lime_apt.app._shown_result import result_shown

    view = _make_view()
    view._dataset, _rrng = _dataset_with_source(tmp_path)
    result_shown(view)
    return view


def test_every_picture_format_and_the_metadata_file_state_the_export_format(tmp_path):
    from PySide6.QtPdf import QPdfDocument

    from lime_apt.app._plot_export import PNG_KEYWORD, export_plot

    view = _view_with_dataset(tmp_path)
    try:
        texts = {}
        for fmt in ("png", "svg", "pdf"):
            picture, beside = export_plot(view.entry, tmp_path / f"p_{fmt}", _settings(fmt=fmt, write_metadata_file=True))
            data = picture.read_bytes()
            if fmt == "png":
                texts[fmt] = _png_text_chunks(data)[PNG_KEYWORD]
            elif fmt == "svg":
                texts[fmt] = ET.fromstring(data).find(f"{SVG_NS}metadata").text
            else:
                document = QPdfDocument()
                assert document.load(str(picture)) == QPdfDocument.Error.None_
                texts[fmt] = document.metaData(QPdfDocument.MetaDataField.Subject).replace("\r\n", "\n")
                document.close()
            texts[f"{fmt} .txt"] = beside.read_text(encoding="utf-8")
        for kind, text in texts.items():
            lime = _lime_section(text.splitlines())
            assert FORMAT_LINE in lime, (kind, lime)
            assert [line.split(" = ")[0] for line in lime] == ["version", "commit", "export format", "exported"], kind
    finally:
        _close_widget(view)


def test_the_data_and_table_csv_of_both_kinds_state_the_export_format(tmp_path):
    from lime_apt.app._plot_data import CSV, CSV_EXCEL_DE, export_data, export_table

    view = _view_with_dataset(tmp_path)
    try:
        for kind in (CSV, CSV_EXCEL_DE):
            for path in (
                export_data(view.entry, tmp_path / f"data_{kind}.csv", kind),
                export_table(view, "Features", {"a": [1, 2]}, {"Threshold": 0.5}, tmp_path / f"table_{kind}.csv", kind),
            ):
                comments = [line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.startswith("#")]
                assert f"# {FORMAT_LINE}" in comments, (path.name, comments[:8])
                assert "# [LIME]" in comments
    finally:
        _close_widget(view)


# -- PLY ----------------------------------------------------------------------------------------------


def _iso_view_with_source(tmp_path):
    """The interface view in the isosurface mode on two spheres, its dataset with its files (a range
    file named and hashed): (app, view)."""
    from synthetic import make_epos_file
    from test_interface_isosurface import (
        _app,
        _iso_idle,
        _iso_view,
        _two_spheres,
        _wait,
    )

    from lime_apt.app.load_worker import Dataset, describe_source
    from lime_apt.io.epos import EPOS_DTYPE, read_epos

    data = _two_spheres()
    path = tmp_path / "spheres.epos"
    make_epos_file(path, np.bincount(data.event), seed=0)
    records = np.fromfile(path, dtype=EPOS_DTYPE)
    records["x"], records["y"], records["z"] = data.x, data.y, data.z
    records.tofile(path)
    rrng = tmp_path / "spheres.rrng"
    rrng.write_text("[Ions]\nNumber=1\nIon1=Fe\n[Ranges]\nNumber=1\nRange1=55.0000 57.0000 Vol:0.01177 Fe:1 Color:FF0000\n")
    app = _app()
    view = _iso_view()
    view.set_dataset(Dataset(name=path.name, epos=read_epos(path), ranges=None, source=describe_source(path, rrng)))
    _wait(app, lambda: _iso_idle(view) and view._last_result.features, what="the features")
    return app, view, rrng


def _ply_comments(path) -> list[str]:
    header = path.read_bytes().split(b"end_header\n", 1)[0].decode("ascii")
    return [line[len("comment ") :] for line in header.splitlines() if line.startswith("comment ")]


def test_the_ply_records_commit_export_format_range_file_and_time(tmp_path, monkeypatch):
    """As the other exports (`source_sections`): commit, export format, the time of the export and
    the range file with its SHA-256 -- after the lines it had before, which stay as they were."""
    from PySide6.QtWidgets import QFileDialog

    from lime_apt.app import _plot_export
    from lime_apt.build_info import lime_commit, lime_version

    _app, view, rrng = _iso_view_with_source(tmp_path)
    try:
        ply_path = tmp_path / "surface.ply"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(ply_path), "PLY (*.ply)")))
        monkeypatch.setattr(_plot_export, "remember_export_dir", lambda directory: None)
        view._on_export_all_surfaces()
        comments = _ply_comments(ply_path)
        assert comments[0] == f"LIME {lime_version()}, isosurface of the interface analysis, coordinates in nm"
        assert f"commit = {lime_commit()}" in comments
        assert FORMAT_LINE in comments
        exported = next(c for c in comments if c.startswith("exported = "))
        assert re.fullmatch(r"exported = \d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d", exported), exported
        assert "dataset = spheres.epos" in comments
        assert "range file = spheres.rrng" in comments
        assert f"range file SHA-256 = {hashlib.sha256(rrng.read_bytes()).hexdigest()}" in comments
        assert any(c.startswith("Threshold = ") for c in comments) and comments[-1].startswith("features = ")
    finally:
        _close_widget(view)


def test_an_empty_surface_gives_a_message_and_no_file(tmp_path, monkeypatch):
    """A feature without a triangle (inventory 0.23: one feature of 489 voxels, every valid voxel
    above the threshold, so no crossing) used to give a PLY with 0 faces and no word."""
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from lime_apt.analysis.isosurface import IsoMesh

    app, view, _rrng = _iso_view_with_source(tmp_path)
    shown, asked = [], []
    try:
        empty = IsoMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int32))
        monkeypatch.setattr(IsoMesh, "select", lambda self, labels: empty)
        monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda _parent, title, text, *a: shown.append((title, text))))
        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: asked.append(a) or (str(tmp_path / "s.ply"), "")))
        for export in (view._on_export_all_surfaces, view._on_export_selected_surfaces):
            shown.clear()
            view._feature_table.selectRow(0)
            app.processEvents()
            export()
            assert shown and shown[-1][0] == "Export surface" and "no surface" in shown[-1][1], shown
        assert asked == [] and not (tmp_path / "s.ply").exists()
    finally:
        _close_widget(view)


# -- the log of a start that failed before Qt ---------------------------------------------------------


def test_the_log_without_qt_starts_with_version_and_commit(tmp_path):
    """Its first line of the run names LIME's version and commit (inventory 0.23, B7), written
    without Qt: in a child process that imports no Qt."""
    log = tmp_path / "logs" / "lime-apt.log"
    code = (
        "import logging, sys\n"
        "from pathlib import Path\n"
        "from lime_apt.app import _startup_errors\n"
        "_startup_errors.log_without_qt(Path(sys.argv[1]))\n"
        "logging.getLogger('lime_apt').critical('the start failed')\n"
        "print(any(m.startswith('PySide6') for m in sys.modules))\n"
    )
    completed = subprocess.run([sys.executable, "-c", code, str(log)], capture_output=True, text=True, timeout=60, check=False)
    assert completed.returncode == 0 and completed.stdout.strip() == "False", completed.stdout + completed.stderr
    from lime_apt.build_info import lime_commit, lime_version

    lines = log.read_text(encoding="utf-8").splitlines()
    assert f"LIME {lime_version()}, commit {lime_commit()}" in lines[0], lines
    assert "the start failed" in lines[1], lines
