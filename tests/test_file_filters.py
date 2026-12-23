"""Issue #150: file dialog filters match upper-case extensions (Qt name filters are
case-sensitive on Linux). All files are synthetic, written to `tmp_path`."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from lime_apt.app._file_filters import (
    ALL_FILES,
    EPOS_FILES,
    RANGE_FILES,
    RRNG_FILES,
    SESSION_FILES,
    open_filter,
)


def test_filter_text_names_all_spellings_and_ends_with_all_files():
    assert open_filter("EPOS files", ".epos") == f"EPOS files (*.epos *.EPOS *.Epos);;{ALL_FILES}"
    assert ALL_FILES == "All files (*)"
    for text, ext in ((EPOS_FILES, "epos"), (RRNG_FILES, "rrng"), (RANGE_FILES, "rrng")):
        assert f"*.{ext} *.{ext.upper()} *.{ext.capitalize()}" in text
        assert text.endswith(";;All files (*)")
    assert "*.limecompare *.LIMECOMPARE *.Limecompare" in SESSION_FILES


@pytest.mark.parametrize("static_filter, ext", [(EPOS_FILES, "epos"), (RRNG_FILES, "rrng")])
def test_qts_own_dialog_lists_every_spelling(static_filter, ext, tmp_path):
    """Qt's own (non-native) dialog, whose filter is case-sensitive on Linux."""
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication, QFileDialog, QFileSystemModel
    from test_app import _close_widget

    app = QApplication.instance() or QApplication([])
    wanted = {f"a.{ext}", f"b.{ext.upper()}", f"c.{ext.capitalize()}"}
    for name in (*wanted, "d.txt", f"e.{ext}x"):
        (tmp_path / name).write_bytes(b"x")
    dialog = QFileDialog(None, "t")
    try:
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
        dialog.setNameFilters(static_filter.split(";;"))
        model = dialog.findChild(QFileSystemModel)
        loop = QEventLoop()
        model.directoryLoaded.connect(loop.quit)
        QTimer.singleShot(5000, loop.quit)
        dialog.setDirectory(str(tmp_path))
        loop.exec()
        app.processEvents()
        root = model.index(str(tmp_path))
        listed = {model.fileName(model.index(r, 0, root)) for r in range(model.rowCount(root))}
        assert listed == wanted
        assert ALL_FILES in dialog.nameFilters()
    finally:
        _close_widget(dialog)


def test_open_dialogs_use_the_helper_filters(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from test_app import _close_widget

    from lime_apt.app.main_window import MainWindow

    seen = []

    def fake(parent, caption, directory, file_filter):
        seen.append(file_filter)
        return "", ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(fake))
    window = MainWindow()
    try:
        window._open_dataset()
        window._ask_rrng_path()
    finally:
        _close_widget(window)
    assert seen == [EPOS_FILES, RRNG_FILES]


def test_meta_analysis_dialogs_use_the_helper_filters(monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from test_app import _close_widget

    from lime_apt.app.meta_analysis_view import MetaAnalysisView

    seen = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda p, c, d, f: (seen.append(f), ("", ""))[1]))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(lambda p, c, d, f: (seen.append(f), ([], ""))[1]))
    view = MetaAnalysisView()
    try:
        view._on_add()
        view._on_open()
    finally:
        _close_widget(view)
    assert seen == [EPOS_FILES, SESSION_FILES]


RRNG_TEXT = """[Ions]
Number=1
Ion1=Al
[Ranges]
Number=1
Range1=26.0000 28.0000 Vol:0.01600 Al:1 Color:33A02C
"""


@pytest.mark.parametrize("suffix", [".EPOS", ".epos", ".Epos"])
def test_files_load_whatever_the_case_of_the_extension(tmp_path, suffix):
    from synthetic import make_epos_file

    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    epos = tmp_path / f"data{suffix}"
    n = make_epos_file(epos, [1, 2, 3, 1], seed=1)
    rrng = tmp_path / f"data{suffix.replace('EPOS', 'RRNG').replace('epos', 'rrng').replace('Epos', 'Rrng')}"
    rrng.write_text(RRNG_TEXT)
    assert len(read_epos(epos).m_n) == n
    assert read_rrng(rrng).range_lower.size == 1
