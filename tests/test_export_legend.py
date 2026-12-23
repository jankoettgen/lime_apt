"""The export dialog's "Legend" switch (issue #130): leaves out a plot's legend, is remembered and
recorded with the export; a plot without a legend is exported as before."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
from test_app import _close_widget

from lime_apt.app._plot_export import (
    ExportSettings,
    export_plot,
    register_plot,
    render_plot,
)


def _app():
    return QApplication.instance() or QApplication([])


class _View(QWidget):
    """A plot with two curves, with a legend, with the legend as a caption, or without either."""

    def __init__(self, legend: bool, caption: str = ""):
        super().__init__()
        self.plot = pg.PlotWidget()
        QVBoxLayout(self).addWidget(self.plot)
        self.legend = self.plot.addLegend() if legend else None
        self.plot.plot([0, 1, 2], [0, 1, 2], name="first")
        self.plot.plot([0, 1, 2], [2, 1, 0], name="second")
        self.entry = register_plot(self, self.plot, "curves", caption=(lambda: caption) if caption else None)
        self.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        self.resize(500, 400)
        self.show()
        _app().processEvents()

    def plot_parameters(self):
        return {}


@pytest.fixture
def view():
    _app()
    built = []

    def make(**kwargs):
        built.append(_View(**kwargs))
        return built[-1]

    try:
        yield make
    finally:
        while built:  # drop the wrappers too: they keep pyqtgraph's parentless menus alive
            _close_widget(built.pop())


def _during_export(v, legend: bool, look):
    seen = {}

    def describe(*_args):
        seen["value"] = look()
        return {}

    data = render_plot(v.entry, ExportSettings(legend=legend, dpi=100), describe=describe).data
    return seen["value"], data


def test_the_switch_leaves_the_legend_out_and_back_on_screen(view):
    v = view(legend=True)
    shown, with_legend = _during_export(v, True, v.legend.isVisible)
    hidden, without = _during_export(v, False, v.legend.isVisible)
    assert shown and not hidden and with_legend != without
    assert v.legend.isVisible()


def test_a_plot_without_a_legend_is_exported_the_same(view):
    v = view(legend=False)
    assert not v.entry.has_legend
    render = [render_plot(v.entry, ExportSettings(legend=on, dpi=100)).data for on in (True, False)]
    assert render[0] == render[1]


def test_a_legend_shown_as_a_caption_is_left_out_too(view):
    v = view(legend=False, caption="solid: first")
    assert v.entry.has_legend
    title = v.plot.getPlotItem().titleLabel
    on, _ = _during_export(v, True, lambda: title.isVisible() and title.text == "solid: first")
    off, _ = _during_export(v, False, lambda: title.isVisible() and title.text == "solid: first")
    assert on and not off


@pytest.mark.parametrize(("kwargs", "legend", "line"), [
    ({"legend": True}, True, "legend = on"), ({"legend": True}, False, "legend = off"),
    ({"legend": False}, False, None),
])  # fmt: skip
def test_the_parameters_file_records_it_for_a_plot_with_a_legend(view, tmp_path, kwargs, legend, line):
    v = view(**kwargs)
    _png, text = export_plot(v.entry, tmp_path / "figure.png", ExportSettings(legend=legend, dpi=100, write_metadata_file=True))
    lines = text.read_text(encoding="utf-8").splitlines()
    assert [x for x in lines if x.startswith("legend")] == ([line] if line else [])


def test_the_dialog_has_the_switch_and_remembers_it(view):
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    assert ExportSettings.load().legend is True
    v = view(legend=True)
    dialog = PlotExportDialog(v.entry)
    try:
        box = dialog._legend_check
        assert box.text() == "Legend" and box.isEnabled() and box.isChecked() and box.toolTip()
        box.setChecked(False)
        settings = dialog.settings()
        assert settings.legend is False
        dialog.settings_to_remember(settings).save()
    finally:
        _close_widget(dialog)
    assert ExportSettings.load().legend is False
    other = view(legend=False)  # no legend: the switch is off limits, the remembered value stays
    dialog = PlotExportDialog(other.entry)
    try:
        assert not dialog._legend_check.isEnabled()
        assert dialog.settings().legend is False
    finally:
        _close_widget(dialog)
