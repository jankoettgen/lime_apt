"""Decay tracks over the Saxey histogram (issue #26, part 1): drawn per channel in the parent's
color above the diagonal, a tooltip with the decay equation, hidden per channel, following the
species selection, in the data export and the plot parameters, remembered across sessions."""

import time

import numpy as np
import pytest
from synthetic import make_epos_file
from test_app import _close_widget, _showing

RRNG = (
    "[Ions]\nNumber=2\nIon1=Ge\nIon2=Te\n[Ranges]\nNumber=4\n"
    "Range1=69.5000 76.5000 Vol:0.02 Ge:1 Color:DC143C\n"
    "Range2=97.5000 102.0000 Vol:0.05 Ge:1 Te:1 Color:008000\n"
    "Range3=119.5000 130.5000 Vol:0.03 Te:1 Color:32CD32\n"
    "Range4=190.0000 206.0000 Vol:0.05 Ge:1 Te:1 Color:008000\n"
)


def _dataset(tmp_path):
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    epos_path = tmp_path / "tracks.epos"
    make_epos_file(epos_path, [1, 2, 3] * 300, seed=0)
    rrng_path = tmp_path / "tracks.rrng"
    rrng_path.write_text(RRNG)
    return Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=read_rrng(rrng_path))


def _wait(app, view, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and (
        view._last_edges is None or (view._worker is not None and view._worker.isRunning())
    ):
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert view._last_edges is not None


def _image_bytes(view) -> bytes:
    return np.asarray(view._image.image).tobytes()


def test_tracks_are_drawn_per_channel_above_the_diagonal_in_a_color_per_parent(tmp_path):
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._plot_common import species_color, theme_color
    from lime_apt.app.saxey_view import TRACK_POSSIBLE_WIDTH, SaxeyView

    app = QApplication.instance() or QApplication([])
    view = _showing(SaxeyView())
    try:
        view._view_settings.reset()
        view._mass_hi_spin.setValue(250.0)
        view.set_dataset(_dataset(tmp_path))
        _wait(app, view)
        before = _image_bytes(view)
        assert view._tracks_checkbox.isEnabled() and not view._tracks_checkbox.isChecked()
        assert view._track_items == []
        labels = [c.label for c in view.decay_channels().channels]
        assert labels == ["GeTe 2+ -> Ge+ + Te+"]

        view._tracks_checkbox.setChecked(True)
        assert len(view._track_items) == 1 and len(view._track_labels) == 1
        channel, item, x, y = view._track_items[0]
        assert np.all(y >= x - 1e-9)  # upper triangle: fragment of lower m/q on x
        assert x[-1] == pytest.approx(channel.fragment_a.mass) and y[-1] == pytest.approx(channel.fragment_b.mass)
        assert x[0] == pytest.approx(channel.parent.mass_to_charge) == y[0]
        pen = item.opts["pen"].color()
        # a color of its own per parent (issue #103), not the range file's color; not counted yet, only a
        # possible channel (issue #101): thin, and faint -- the color as at 60 % opacity on the map's ground
        style = view.track_styles()[channel.parent]
        assert style.name == "orange" and style.color != tuple(species_color("008000").getRgb()[:3])
        ground = view.map_ground()
        faint = tuple(round(0.6 * c + 0.4 * g) for c, g in zip(style.color, ground))
        assert (pen.red(), pen.green(), pen.blue()) == faint != tuple(theme_color("neutral_curve")[:3])
        assert item.opts["pen"].widthF() == pytest.approx(TRACK_POSSIBLE_WIDTH * view._plot.devicePixelRatioF())
        assert view._track_labels[0].toPlainText() == "1"
        # the histogram itself is untouched
        assert _image_bytes(view) == before
        params = view.plot_parameters()
        assert params["Show decay tracks"] is True
        assert params["decay tracks shown (channel numbers)"] == "1"

        # tooltip near the track, nothing far from it
        alpha = 0.5
        tx, ty = channel.mean_track(alpha)
        text = view.decay_track_text_at(float(tx), float(ty))
        assert text.startswith("#1  GeTe²⁺ → Ge⁺ + Te⁺")
        assert "α = 1" in text and "α = 0" in text
        assert view.decay_track_text_at(20.0, 240.0) is None

        view.set_channel_shown(1, False)
        assert view._track_items == []
        view.set_channel_shown(1, True)
        assert len(view._track_items) == 1
    finally:
        view._view_settings.reset()
        _close_widget(view)


def test_tracks_follow_the_species_selection_and_are_in_the_data_export(tmp_path):
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._plot_data import plot_data
    from lime_apt.app._plot_export import exportable_plots
    from lime_apt.app.saxey_view import SaxeyView

    app = QApplication.instance() or QApplication([])
    dataset = _dataset(tmp_path)
    view = _showing(SaxeyView())
    try:
        view._view_settings.reset()
        view._mass_hi_spin.setValue(250.0)
        view.set_dataset(dataset)
        _wait(app, view)
        view._tracks_checkbox.setChecked(True)
        entry = next(e for e in exportable_plots(view) if e.title == "Saxey histogram")
        table = plot_data(entry)
        names = {block.name for block in table.blocks}
        assert "decay track #1 GeTe 2+ -> Ge+ + Te+" in names

        # deselecting the parent species removes its channel and the track
        dataset.disabled_species = {"GeTe"}
        view.refresh_species_selection()
        assert view.decay_channels().channels == ()
        assert view._track_items == []
        assert not view._tracks_checkbox.isEnabled()
        dataset.disabled_species = set()
        view.refresh_species_selection()
        assert len(view._track_items) == 1
    finally:
        view._view_settings.reset()
        _close_widget(view)


def test_show_decay_tracks_is_remembered(tmp_path):
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.saxey_view import SaxeyView

    QApplication.instance() or QApplication([])
    first = SaxeyView()
    second = None
    try:
        first._view_settings.reset()
        first._tracks_checkbox.setEnabled(True)
        first._tracks_checkbox.setChecked(True)
        second = SaxeyView()
        assert second._tracks_checkbox.isChecked()
    finally:
        first._view_settings.reset()
        _close_widget(first)
        _close_widget(second)


def test_without_a_range_file_the_track_controls_are_off(tmp_path):
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.saxey_view import SaxeyView
    from lime_apt.io.epos import read_epos

    QApplication.instance() or QApplication([])
    epos_path = tmp_path / "plain.epos"
    make_epos_file(epos_path, [1, 2] * 100, seed=1)
    view = SaxeyView()
    try:
        view.set_dataset(Dataset(name="plain", epos=read_epos(epos_path), ranges=None))
        assert not view._tracks_checkbox.isEnabled()
        assert view._decay_panel.table_text() == []
        assert view.decay_channels() is None
    finally:
        _close_widget(view)


