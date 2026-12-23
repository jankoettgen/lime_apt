"""The export dialog, the right-click entry and the button of a plot (issue #27)."""

from __future__ import annotations

import pytest
from test_app import _close_widget
from test_plot_export import _make_view, _settings

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_the_dialog_shows_a_preview_that_follows_the_settings():
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    view = _make_view()
    dialog = None
    try:
        dialog = PlotExportDialog(view.entry, view)
        first = dialog._preview.pixmap().toImage()
        assert not first.isNull()
        dialog._font_spin.setValue(20)
        dialog._width_spin.setValue(60.0)
        dialog.update_preview()
        second = dialog._preview.pixmap().toImage()
        assert second != first
        assert dialog._size_label.text().startswith("60.0 × 90.0 mm")
        assert dialog._export_button.isEnabled()
    finally:
        _close_widget(dialog)
        _close_widget(view)


def test_exporting_from_the_dialog_writes_the_files_and_remembers_the_settings(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    from lime_apt.app._plot_export import ExportSettings, last_export_dir
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    asked = []

    def save_file_name(parent, caption, start, filter_text):
        asked.append((start, filter_text))
        return str(tmp_path / "chosen.svg"), filter_text

    monkeypatch.setattr(QFileDialog, "getSaveFileName", save_file_name)
    view = _make_view()
    dialog = None
    try:
        dialog = PlotExportDialog(view.entry, view)
        dialog._format_combo.setCurrentIndex(dialog._format_combo.findData("svg"))
        dialog._line_spin.setValue(0.5)
        dialog._metadata_check.setChecked(True)
        dialog._on_export()
        assert [p.name for p in dialog.exported] == ["chosen.svg", "chosen.txt"]
        assert asked[0][0].endswith("plot_Test_view_Test_plot.svg") and "*.svg" in asked[0][1]
        assert ExportSettings.load().fmt == "svg" and ExportSettings.load().line_width_pt == 0.5
        assert last_export_dir() == str(tmp_path)
    finally:
        _close_widget(dialog)
        _close_widget(view)


def test_a_cancelled_file_choice_exports_nothing(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    from lime_apt.app._plot_export import ExportSettings
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: ("", ""))
    view = _make_view()
    dialog = None
    try:
        dialog = PlotExportDialog(view.entry, view)
        dialog._on_export()
        assert dialog.exported == [] and list(tmp_path.iterdir()) == []
        assert ExportSettings.load() == ExportSettings()  # nothing saved
    finally:
        _close_widget(dialog)
        _close_widget(view)


def test_a_square_plot_is_fitted_into_the_frame(tmp_path, monkeypatch):
    """Saxey keeps its plot area square: the height field is editable like the width (issue #83;
    it used to follow from the width), the export has the frame set, and the ViewBox is square
    when it is rendered."""
    from lime_apt.app._plot_export import exportable_plots, render_plot
    from lime_apt.app._plot_export_dialog import PlotExportDialog
    from lime_apt.app.saxey_view import SaxeyView

    _app()
    view = SaxeyView()
    view.resize(900, 800)
    view.show()
    dialog = None
    try:
        entry = exportable_plots(view)[0]  # the Saxey histogram; the decay channels' chart is the second
        assert entry.square
        dialog = PlotExportDialog(entry, view)
        assert dialog._height_spin.isEnabled()
        dialog._height_spin.setValue(55.0)
        rendered = render_plot(entry, dialog.settings(), measure_only=True)
        assert rendered.height_mm == pytest.approx(55.0, abs=0.05)
        dialog.update_preview()
        assert "the figure occupies" in dialog._size_label.text()
        # The ViewBox is square when the export is rendered: measured at the final render.
        sizes = []
        scene_type = type(entry.item.scene())
        original = scene_type.render

        def recording_render(self, painter, target=None, source=None, *args):
            if target is not None and target.width() > 8:  # not the scratch renders that settle the layout
                view_box = entry.item.getViewBox()
                sizes.append((view_box.width(), view_box.height()))
            return original(self, painter, target, source, *args)

        monkeypatch.setattr(scene_type, "render", recording_render)
        render_plot(entry, _settings(width_mm=100.0))
        monkeypatch.undo()
        width, height = sizes[-1]
        assert width == pytest.approx(height, abs=0.1)
    finally:
        _close_widget(dialog)
        _close_widget(view)


def _square_entry(view):
    from lime_apt.app._plot_export import register_plot

    return register_plot(view, view.plot, "Square plot", square=True, button=False)


def _export_from(dialog, monkeypatch, path):
    from PySide6.QtWidgets import QFileDialog

    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    dialog._on_export()
    assert dialog.exported


def test_a_square_plot_has_a_square_frame_until_its_height_is_set(tmp_path, monkeypatch):
    """Issue #83: for a plot with a square plot area the frame is square by default -- the height
    follows the width -- while another plot keeps its own height (90 mm by default)."""
    from lime_apt.app._plot_export import ExportSettings
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    view = _make_view()
    dialogs = []
    try:
        square = PlotExportDialog(_square_entry(view), view)
        dialogs.append(square)
        assert (square._width_spin.value(), square._height_spin.value()) == (120.0, 120.0)
        square._width_spin.setValue(150.0)
        assert square._height_spin.value() == 150.0
        assert (square.settings().width_mm, square.settings().height_mm) == (150.0, 150.0)
        other = PlotExportDialog(view.entry, view)
        dialogs.append(other)
        assert (other._width_spin.value(), other._height_spin.value()) == (120.0, 90.0)
        _export_from(square, monkeypatch, tmp_path / "square.png")
        stored = ExportSettings.load()
        assert (stored.width_mm, stored.height_mm, stored.square_height_mm) == (150.0, 90.0, 0.0)  # still following
    finally:
        for dialog in dialogs:
            _close_widget(dialog)
        _close_widget(view)


def test_a_frame_set_for_square_plots_is_remembered_apart_from_the_others(tmp_path, monkeypatch):
    """A height set by hand in a square plot's dialog is that plot's frame and is remembered for
    the square plots (the width no longer moves it); another plot's height stays as it was, and
    an export of another plot leaves the square plots' frame alone. A height set to the width
    follows it again."""
    from lime_apt.app._plot_export import ExportSettings
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    view = _make_view()
    dialogs = []
    try:
        square_entry = _square_entry(view)
        first = PlotExportDialog(square_entry, view)
        dialogs.append(first)
        first._height_spin.setValue(80.0)
        first._width_spin.setValue(140.0)
        assert first._height_spin.value() == 80.0  # set by hand: no longer follows
        _export_from(first, monkeypatch, tmp_path / "a.png")
        stored = ExportSettings.load()
        assert (stored.width_mm, stored.height_mm, stored.square_height_mm) == (140.0, 90.0, 80.0)

        other = PlotExportDialog(view.entry, view)
        dialogs.append(other)
        assert other._height_spin.value() == 90.0
        other._height_spin.setValue(70.0)
        _export_from(other, monkeypatch, tmp_path / "b.png")
        stored = ExportSettings.load()
        assert (stored.height_mm, stored.square_height_mm) == (70.0, 80.0)

        again = PlotExportDialog(square_entry, view)
        dialogs.append(again)
        assert (again._width_spin.value(), again._height_spin.value()) == (140.0, 80.0)  # the frame set is kept
        again._width_spin.setValue(100.0)
        assert again._height_spin.value() == 80.0
        again._height_spin.setValue(100.0)  # the width: follows it again
        again._width_spin.setValue(110.0)
        assert again._height_spin.value() == 110.0
        _export_from(again, monkeypatch, tmp_path / "c.png")
        assert ExportSettings.load().square_height_mm == 0.0
    finally:
        for dialog in dialogs:
            _close_widget(dialog)
        _close_widget(view)


def test_the_right_click_menu_offers_export_plot_instead_of_pyqtgraphs_export(monkeypatch):
    """Every registered plot's scene carries "Export plot…" and "Export data…" (issue #56;
    pyqtgraph's own "Export..." is gone); they open the dialog, and the data export, of the
    plot that was clicked."""
    from lime_apt.app import _plot_export
    from lime_apt.app._plot_data import DATA_ACTION_TEXT
    from lime_apt.app._plot_export import EXPORT_ACTION_TEXT

    view = _make_view()
    opened, data = [], []
    monkeypatch.setattr(_plot_export.ExportablePlot, "open_dialog", lambda self: opened.append(self))
    monkeypatch.setattr(_plot_export.ExportablePlot, "open_data_export", lambda self: data.append(self))
    try:
        scene = view.plot.scene()
        assert [a.text() for a in scene.contextMenu] == [EXPORT_ACTION_TEXT, DATA_ACTION_TEXT]

        class Event:
            acceptedItem = view.plot.getViewBox()

        actions = scene.getContextMenus(Event())
        assert [a.text() for a in actions] == [EXPORT_ACTION_TEXT, DATA_ACTION_TEXT]
        actions[0].trigger()
        actions[1].trigger()
        assert opened == [view.entry] and data == [view.entry]
        assert [a.text() for a in view.entry.button.menu().actions()] == [EXPORT_ACTION_TEXT, DATA_ACTION_TEXT]
    finally:
        _close_widget(view)


def test_a_plot_without_a_menu_of_its_own_gets_one_with_only_the_export_entry(monkeypatch):
    """The succession matrix switches pyqtgraph's menu off: a right-click raises a menu with just
    "Export plot…" and "Export data…" -- not pyqtgraph's menu with "Plot Options" of the
    PlotItem added -- which open the dialog and the data export of that plot."""
    from lime_apt.app import _plot_export
    from lime_apt.app._plot_data import DATA_ACTION_TEXT
    from lime_apt.app._plot_export import EXPORT_ACTION_TEXT, exportable_plots
    from lime_apt.app.succession_view import SuccessionView

    _app()
    view = SuccessionView()
    opened = []
    monkeypatch.setattr(_plot_export.ExportablePlot, "open_dialog", lambda self: opened.append(self))
    try:
        (entry,) = exportable_plots(view)
        view_box = entry.item.getViewBox()
        assert view_box.menuEnabled()
        menu = entry.export_only_menu()
        assert [a.text() for a in menu.actions()] == [EXPORT_ACTION_TEXT, DATA_ACTION_TEXT]
        assert view_box.getContextMenus(None) == []
        assert view_box.raiseContextMenu == entry._raise_export_only_menu
        menu.actions()[0].trigger()
        assert opened == [entry]
    finally:
        _close_widget(view)


def test_every_plot_has_an_export_button_in_its_top_right_corner():
    view = _make_view()
    try:
        button = view.entry.button
        assert button is not None and button.parent() is view.plot
        _app().processEvents()
        assert button.geometry().right() >= view.plot.width() - 4 and button.geometry().top() <= 4
        assert "Export" in button.toolTip()
    finally:
        _close_widget(view)


def test_a_view_that_is_computing_cannot_be_exported_from_the_dialog():
    from PySide6.QtCore import QThread

    from lime_apt.app._plot_export_dialog import PlotExportDialog

    view = _make_view()

    class Waiting(QThread):
        def run(self):
            self.msleep(400)

    worker = Waiting(view)
    dialog = None
    try:
        worker.start()
        dialog = PlotExportDialog(view.entry, view)
        assert not dialog._export_button.isEnabled()
        assert "being computed" in dialog._message_label.text()
    finally:
        worker.wait()
        _close_widget(dialog)
        _close_widget(view)


def test_the_font_field_offers_the_installed_fonts_with_calibri_by_default_and_is_remembered(tmp_path, monkeypatch):
    """Issue #61: "Font", Calibri by default, a choice of the installed fonts (Carlito, which
    comes with LIME, among them), remembered like the other export settings."""
    from PySide6.QtWidgets import QFileDialog

    from lime_apt.app._fonts import font_installed
    from lime_apt.app._plot_export import ExportSettings
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(tmp_path / "chosen.pdf"), args[-1]))
    view = _make_view()
    dialog = None
    try:
        dialog = PlotExportDialog(view.entry, view)
        combo = dialog._family_combo
        assert dialog.settings().font_family == "Calibri"
        families = [combo.itemData(i) for i in range(combo.count())]
        assert "Carlito" in families
        # Calibri is always the data of its entry, installed or not; what differs is the text and
        # the note: "Calibri" and no note where it is installed, "Calibri (not installed)" and the
        # note where it is not (the entry stays: the choice is Calibri, the export takes Carlito).
        assert families.count("Calibri") == 1
        assert combo.itemText(combo.findData("Calibri")) == (
            "Calibri" if font_installed("Calibri") else "Calibri (not installed)"
        )
        assert dialog._family_note.isHidden() == font_installed("Calibri")
        combo.setCurrentIndex(combo.findData("Carlito"))
        assert dialog.settings().font_family == "Carlito"
        dialog._on_export()
        assert ExportSettings.load().font_family == "Carlito"
    finally:
        _close_widget(dialog)
        _close_widget(view)


def test_without_calibri_the_font_field_keeps_calibri_and_says_carlito_is_used(monkeypatch):
    from lime_apt.app import _fonts
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    real = _fonts.font_installed
    monkeypatch.setattr(_fonts, "font_installed", lambda family: family != "Calibri" and real(family))
    view = _make_view()
    dialog = None
    try:
        dialog = PlotExportDialog(view.entry, view)
        combo = dialog._family_combo
        assert combo.currentText() == "Calibri (not installed)"
        assert dialog.settings().font_family == "Calibri"
        assert [combo.itemData(i) for i in range(combo.count())].count("Calibri") == 1
        assert not dialog._family_note.isHidden()
        assert dialog._family_note.text() == "Calibri is not installed; the export uses Carlito."
    finally:
        _close_widget(dialog)
        _close_widget(view)


def test_the_font_note_is_not_cut_off_when_it_wraps_in_a_narrow_dialog(monkeypatch):
    """Without Calibri the note under "Font" ("Calibri is not installed; the export uses
    Carlito.") is shown, and in the narrowest the dialog gets it wraps onto a second line. The
    dialog's minimum height used to be that of the unwrapped text, so the row was one line high and
    the second line cut off (seen on Linux, where Calibri is missing); now the dialog is at least as
    tall as its layout needs at its current width."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app import _fonts
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    real = _fonts.font_installed
    monkeypatch.setattr(_fonts, "font_installed", lambda family: family != "Calibri" and real(family))
    app = _app()
    view = _make_view()
    dialog = None
    try:
        dialog = PlotExportDialog(view.entry, view)
        dialog.show()
        note = dialog._family_note
        for width in (dialog.minimumWidth(), dialog.minimumWidth() + 150, 2 * dialog.minimumWidth()):
            dialog.resize(width, 300)  # too short for everything: the minimum height must say so
            for _ in range(10):
                app.processEvents()
            assert not note.isHidden() and note.text()
            needs = note.heightForWidth(note.width())
            assert note.height() >= needs, (width, note.width(), note.height(), needs)
            assert dialog.height() >= dialog.layout().minimumHeightForWidth(dialog.width()), width
        assert QApplication.instance() is app
    finally:
        _close_widget(dialog)
        _close_widget(view)
