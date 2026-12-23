"""The pictures of the user guide, taken of the real program on synthetic data (issue #118).

    uv run python packaging/guide_screenshots.py [--only NAME ...] [--out DIR]

Writes every shot of `SHOTS` as `<name>.png` into `docs/user_guide/img/` and sets the `width` of
every `<img>` of `docs/user_guide.md` that shows one to the picture's width in points, so the page
shows it at the size of the program on screen; then rebuild the page
(`packaging/build_user_guide.py`).

- **The data:** `tests/synthetic_guide.write_dataset`, a synthetic Al-Co-Nb dataset from the
  generators of the test suite, written into a temporary folder and loaded through the program's
  own loader, as a user would; the shots of the Dead time tab take its variant with a dead time
  (`dead_time=True`), the shots of the Pair correlation tab too (its hits of an event land together),
  the shot of the Succession tab the variant with Co after Al (`succession=True`). The tabs Field,
  Interface and 3D volume take `write_structured_dataset` (a boundary, two spheres and two charge
  states of Al), the meta analysis five measurements of its series. No measurement enters a picture.
- **Nothing remembered, nothing carried over:** every shot starts as at a first start of the program
  (`fresh_start`): in an empty settings folder of its own, removed afterwards, and in a new main
  window, deleted afterwards. So every tab is at its defaults, the explanation cards are closed, and
  no setting, splitter, window size, view open last, recent file or export choice of one shot reaches
  the next, nor a dataset or its cached results. A run of all shots and every shot taken alone
  (`--only`) give the same pictures, in any order. No shot builds on another; one that had to would
  say so in its docstring ("needs: ...") and be the only place where state is passed on. The
  synthetic data is written once per run: it is only read (the loader builds a new `Dataset`, with
  its own result cache, for every shot).
- **Light, and dark once:** a shot is taken in light mode -- Qt's color scheme (the window, the
  controls) and the plot background both light; the shots ending in `_dark` in dark mode, both dark.
  Nothing depends on the scheme of the machine.
- **Fixed size:** the main window is laid out at `WINDOW` points (or the size a shot names) and
  rendered into an image of `SCALE` times that, whatever the screen's device pixel ratio. A shot of a
  tab is cut to the tab.
- **The same picture every run:** the window is shown (the tabs compute when shown) but not put on
  the screen (`WA_DontShowOnScreen`), so the mouse pointer cannot highlight anything; a shot is
  rendered once no background computation runs any more.

A shot is a function of the main window that brings it into the state to show and returns the
widget to render. The 3D views (OpenGL) render like every other widget: `QWidget.render` draws a
`QOpenGLWidget` from its framebuffer, also of a window that is not on the screen (checked on Windows
with a graphics card; the image is the same with the window on the screen).
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

GUIDE = ROOT / "docs" / "user_guide.md"
IMAGES = ROOT / "docs" / "user_guide" / "img"
WINDOW = (1100, 700)
SCALE = 2


def _settle(app, seconds: float = 0.3) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def _wait_idle(app, timeout: float = 120.0) -> None:
    """Until no background computation runs (the program's busy count is 0) for half a second."""
    from lime_apt.app._busy import busy_count

    end = time.monotonic() + timeout
    quiet_since = None
    while time.monotonic() < end:
        app.processEvents()
        if busy_count() == 0:
            quiet_since = quiet_since or time.monotonic()
            if time.monotonic() - quiet_since > 0.5:
                return
        else:
            quiet_since = None
        time.sleep(0.02)
    raise TimeoutError("background work did not finish")


def _select_view(window, class_name: str):
    """Make the tab of the view `class_name` current in the shown dataset's tabs; return the view."""
    from PySide6.QtWidgets import QTabWidget

    tabs = window._view_area.currentWidget()
    assert isinstance(tabs, QTabWidget)
    for index in range(tabs.count()):
        if type(tabs.widget(index)).__name__ == class_name:
            tabs.setCurrentIndex(index)
            return tabs.widget(index)
    raise LookupError(class_name)


# --- the shots ------------------------------------------------------------------------------------


def getting_started_window(window):
    """The whole window: the dataset list, the tabs, the Multiplicity tab at its defaults."""
    _select_view(window, "MultiplicityView")
    return window


def getting_started_export_dialog(window):
    """The export dialog of the mass spectrum at its first settings (nothing remembered)."""
    from PySide6.QtCore import Qt

    from lime_apt.app._plot_export import exportable_plots
    from lime_apt.app._plot_export_dialog import PlotExportDialog

    view = _select_view(window, "MassSpectrumView")
    dialog = PlotExportDialog(exportable_plots(view)[0], window)  # a child of the window: goes with it
    dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    dialog.show()
    return dialog


def getting_started_settings_groups(window):
    """The settings of the Field tab with the group Background opened and switched on: a changed
    value highlighted in its header."""
    view = _select_view(window, "FieldView")
    view._background_check.setChecked(True)
    groups = view.settings_groups()
    groups[1].set_expanded(True, remember=False)
    return view._settings_panel


def field_overview(window):
    """The Field tab on the structured dataset: the pair Al ++/+, its result, the detector map (the
    field higher in the middle) and the course (rising with the depth)."""
    return _select_view(window, "FieldView")


def _interface(window, mode: str):
    """The Interface tab in `mode`, the 3D image and the side panel (proxigram, plane or features)
    side by side in equal widths."""
    view = _select_view(window, "InterfaceView")
    _wait_idle(_app())
    view._mode_combo.setCurrentIndex(view._mode_combo.findData(mode))
    _wait_idle(_app())
    _split_interface(view)
    return view


def _split_interface(view) -> None:
    """The splitter between the 3D image and the side panel at equal widths, chosen as a drag of the
    divider would (otherwise the view's own split, issue #149, takes over again at the next change
    of the feature table's columns)."""
    from PySide6.QtWidgets import QSplitter

    from lime_apt.app._splitter_common import mark_user_split

    (splitter,) = [s for s in view.findChildren(QSplitter) if s.indexOf(view._gl_holder) >= 0]
    splitter.setSizes([splitter.width() // 2, splitter.width() - splitter.width() // 2])
    mark_user_split(splitter)


def interface_plane(window):
    """The Interface tab in the plane mode: the plane through the Co concentration's boundary, the
    proxigram of the local PME, the Co ions and the Al atoms across it (issue #148)."""
    view = _interface(window, "plane")
    view._quantity_button.set_selection({"pme": True, "ions": ["Co"], "elements": ["Al"]})
    view._field_combo.setCurrentIndex(view._field_combo.findData("concentration"))
    view._species_combo.setCurrentIndex(view._species_combo.findText("Co"))
    view._threshold_spin.setValue(0.3)
    _wait_idle(_app())
    _split_interface(view)  # again: the plane's summary, once there, asked for room
    return view


def interface_isosurface(window):
    """The Interface tab in the isosurface mode: the two spheres of higher local PME as features,
    the proxigram over the distance to their surface."""
    view = _interface(window, "isosurface")
    view._field_combo.setCurrentIndex(view._field_combo.findData("pme"))  # the default, stated
    view._threshold_spin.setValue(0.45)
    return view


def volume_3d(window):
    """The 3D volume tab: the local PME at 2 nm voxels (the spheres show), its profile along z."""
    view = _select_view(window, "PmeVolumeView")
    _wait_idle(_app())
    view._bin_size_spin.setValue(2.0)
    view._min_counts_spin.setValue(10)
    return view


def volume_3d_map(window):
    """The 3D volume tab's 2D display: the side view at 0 degrees (the boundary and the spheres)."""
    view = _select_view(window, "PmeVolumeView")
    _wait_idle(_app())
    view._bin_size_spin.setValue(2.0)
    view._display_combo.setCurrentIndex(view._display_combo.findData("2d"))
    view._projection.view_combo.setCurrentIndex(view._projection.view_combo.findData("side"))
    return view


_SERIES = None  # the folder of the meta analysis' series, written once


def meta_analysis(window):
    """The meta analysis of five measurements of the synthetic series, with laser energies entered:
    PME against the field, the local points, a quadratic fit."""
    import synthetic_guide

    global _SERIES
    app = _app()
    if _SERIES is None:
        _SERIES = tempfile.TemporaryDirectory(prefix="lime-guide-series-", ignore_cleanup_errors=True)
        for k in range(5):
            synthetic_guide.write_structured_dataset(Path(_SERIES.name), measurement=k)
    folder = Path(_SERIES.name)
    window._show_meta_analysis()
    view = window._meta_view
    paths = [str(folder / f"{synthetic_guide.NAME_SERIES}{k}.epos") for k in range(5)]
    view.add_measurements(paths, str(folder / f"{synthetic_guide.NAME_SERIES}0.rrng"))
    _wait_idle(app)
    for k in range(5):
        view.set_metadata(k, "label", f"series {k + 1}")
        view.set_metadata(k, "laser_energy_pJ", 20.0 + 10.0 * k)
    view.compute()
    end = time.monotonic() + 300
    while view._worker is not None and view._worker.isRunning() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.02)
    _wait_idle(app)
    view._fit_checks[1].setChecked(False)
    view._fit_checks[2].setChecked(True)
    view._splitter.setSizes([230, 600])  # every row of the table in view
    return view


def mass_spectrum_overview(window):
    """The Mass spectrum tab at its defaults: m/n, linear, the ranges colored in."""
    return _select_view(window, "MassSpectrumView")


def mass_spectrum_log(window):
    """The Mass spectrum tab with the logarithmic y-axis: the background and the decays between the peaks."""
    view = _select_view(window, "MassSpectrumView")
    view._log_checkbox.setChecked(True)
    return view


def mass_spectrum_tof(window):
    """The Mass spectrum tab over the time of flight."""
    view = _select_view(window, "MassSpectrumView")
    view._x_axis_combo.setCurrentIndex(view._x_axis_combo.findData("tof"))
    return view


def _saxey(window):
    """The Saxey tab framed to the synthetic spectrum (0-130 Da; the mass range is not remembered)."""
    view = _select_view(window, "SaxeyView")
    view._mass_hi_spin.setValue(130.0)
    view._mass_lo_spin.setValue(0.0)
    return view


def saxey_overview(window):
    """The Saxey tab: raw counts with the decay tracks drawn (possible, not counted yet)."""
    view = _saxey(window)
    view._tracks_checkbox.setChecked(True)
    return view


def saxey_decay_channels(window):
    """The significance with the section "Decay channels" open and counted."""
    view = _saxey(window)
    view._mode_combo.setCurrentIndex(view._mode_combo.findData("significance"))
    view._tracks_checkbox.setChecked(True)
    view._decay_panel._header.setChecked(True)
    _wait_idle(_app())
    view._decay_panel._compute_button.click()
    return view


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance()


def correlations(window):
    """The Correlations tab at its defaults: m/n against the time of flight."""
    return _select_view(window, "CorrelationsView")


def correlations_profile(window):
    """The PME profile over the standing voltage."""
    view = _select_view(window, "CorrelationsView")
    view._mode_combo.setCurrentIndex(view._mode_combo.findData("pme_profile"))
    _wait_idle(_app())  # the controls are locked while it computes; a change meanwhile is not taken
    view._field_a_combo.setCurrentIndex(view._field_a_combo.findData("voltage"))
    return view


def pair_correlation(window):
    """The Pair correlation tab at its defaults (g(r)), on the dataset whose events land together."""
    return _select_view(window, "PairCorrelationView")


def pair_correlation_mode2(window):
    """Mode 2: multiples against successive singles, up to 50 pulses apart (the synthetic events are
    rarely in consecutive pulses, so N = 1 leaves few pairs)."""
    view = _select_view(window, "PairCorrelationView")
    view._mode_combo.setCurrentIndex(view._mode_combo.findData("successive_singles"))
    _wait_idle(_app())
    view._parameter_spin.setValue(50)
    return view


def coevaporation(window):
    """The Co-evaporation tab at its defaults (doubles)."""
    return _select_view(window, "CoevaporationView")


def succession(window):
    """The Succession tab on the dataset with Co after Al, the cell Al -> Co held."""
    view = _select_view(window, "SuccessionView")
    _wait_idle(_app())
    view._pinned = ("Al", "Co")
    view._update_marker()
    view._update_detail()
    return view


def composition(window):
    """The Composition tab."""
    return _select_view(window, "CompositionView")


def pulse_statistics(window):
    """The Pulse statistics tab at its defaults."""
    return _select_view(window, "PulseStatisticsView")


def dead_time(window):
    """The Dead time tab at its defaults, on the dataset with a dead time."""
    return _select_view(window, "DeadTimeView")


def multiplicity_overview(window):
    """The Multiplicity tab at its defaults."""
    return _select_view(window, "MultiplicityView")


def multiplicity_correction(window):
    """The Multiplicity tab with the efficiency correction on (eps 0.80 +- 0.02)."""
    view = _select_view(window, "MultiplicityView")
    view._correction_checkbox.setChecked(True)
    return view


def multiplicity_split_events(window):
    """The section "Events split across pulses" opened."""
    view = _select_view(window, "MultiplicityView")
    view._split_panel._header.setChecked(True)
    return view


# Name -> (shot, dark, dataset). The pictures are light; dark only to show that the program follows
# the scheme. The dataset: "standard", "dead_time" (`synthetic_guide.write_dataset(dead_time=True)`: the
# hits of an event land together, a dead time loses some) or "succession" (`succession=True`: Co after Al).
SHOTS = {
    "getting_started_window_light": (getting_started_window, False, "standard"),
    "getting_started_window_dark": (getting_started_window, True, "standard"),
    "getting_started_export_dialog_light": (getting_started_export_dialog, False, "standard"),
    "getting_started_settings_groups_light": (getting_started_settings_groups, False, "standard"),
    "mass_spectrum_overview_light": (mass_spectrum_overview, False, "standard"),
    "mass_spectrum_log_light": (mass_spectrum_log, False, "standard"),
    "composition_light": (composition, False, "standard"),
    "multiplicity_overview_light": (multiplicity_overview, False, "standard"),
    "multiplicity_correction_light": (multiplicity_correction, False, "standard"),
    "multiplicity_split_events_light": (multiplicity_split_events, False, "standard"),
    "pulse_statistics_light": (pulse_statistics, False, "standard"),
    "dead_time_light": (dead_time, False, "dead_time"),
    "mass_spectrum_tof_light": (mass_spectrum_tof, False, "standard"),
    "saxey_overview_light": (saxey_overview, False, "standard"),
    "saxey_decay_channels_light": (saxey_decay_channels, False, "standard", (1300, 800)),
    "correlations_light": (correlations, False, "standard"),
    "correlations_profile_light": (correlations_profile, False, "standard"),
    "pair_correlation_light": (pair_correlation, False, "dead_time"),
    "pair_correlation_mode2_light": (pair_correlation_mode2, False, "dead_time"),
    "coevaporation_light": (coevaporation, False, "standard"),
    "succession_light": (succession, False, "succession"),
    "field_overview_light": (field_overview, False, "structure", (1100, 1000)),
    "interface_plane_light": (interface_plane, False, "structure"),
    "interface_isosurface_light": (interface_isosurface, False, "structure"),
    "volume_3d_light": (volume_3d, False, "structure"),
    "volume_3d_map_light": (volume_3d_map, False, "structure"),
    "meta_analysis_light": (meta_analysis, False, "standard", (1100, 900)),
}


# --- taking them ----------------------------------------------------------------------------------


def _render(widget, path: Path) -> tuple[int, int]:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QImage, QPainter

    size = widget.size()
    image = QImage(size.width() * SCALE, size.height() * SCALE, QImage.Format.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(SCALE)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    widget.render(painter, QPoint(0, 0))
    painter.end()
    image = image.convertToFormat(QImage.Format.Format_RGB32)
    image.setDotsPerMeterX(round(96 * SCALE / 0.0254))
    image.setDotsPerMeterY(round(96 * SCALE / 0.0254))
    if not image.save(str(path), "PNG"):
        raise OSError(f"could not write {path}")
    return image.width(), image.height()


def set_widths(markdown: str, widths: dict[str, int]) -> str:
    """`markdown` with the `width` of every `<img>` of a picture in `widths` (name -> points) set."""

    def replace(match: re.Match) -> str:
        name = match.group(2)
        if name not in widths:
            return match.group(0)
        return f'{match.group(1)}width="{widths[name]}"'

    return re.sub(r'(<img src="user_guide/img/([\w-]+)\.png" )width="[^"]*"', replace, markdown)


def fresh_start(folder: str | Path) -> None:
    """Everything LIME keeps between starts as at its first start: the settings store in the empty
    folder `folder`. That is all it keeps: every setting goes through `make_settings` (the views'
    settings, the open settings groups, the splitters, the window's size and the view open last, the
    recent files and folders, the export dialog's choices, the explanation cards' state -- which a card
    keeps in memory too, read again from a new store), and the program writes no other file between
    starts (its log only from `main()`). What a shot changes beyond the store lives in its main window,
    which `_close` deletes."""
    from lime_apt.app._settings_common import isolate_settings

    isolate_settings(folder)


def _close(app, window) -> None:
    """Delete the main window of a shot, with its datasets, their results and every view: wait for its
    workers, close it, and flush its own deferred deletion -- outside an event loop `deleteLater` alone
    never runs, and the windows of earlier shots stayed alive to the end of the run."""
    import gc

    from PySide6.QtCore import QCoreApplication, QEvent, QThread

    for thread in window.findChildren(QThread):
        if thread.isRunning() and not thread.wait(60_000):
            raise TimeoutError(f"{type(thread).__name__} still running")
    app.processEvents()
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
    gc.collect()  # in the main thread, not in the next shot's workers (a collection in a worker thread can hang the main thread; issue #51)
    _settle(app)


def run(out: Path, names: list[str]) -> dict[str, int]:
    """Take the shots `names`, each from a fresh start (`fresh_start`, a new main window); returns their
    widths in points."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._settings_common import isolate_settings

    isolate_settings()  # the application's names, before anything reads a setting
    app = QApplication.instance() or QApplication(sys.argv[:1])

    import synthetic_guide

    from lime_apt.app._fonts import register_fonts
    from lime_apt.app._number_fields import install_number_locale
    from lime_apt.app._palette import install_brand_palette

    install_number_locale()
    install_brand_palette(app)
    register_fonts()
    data_folder = tempfile.TemporaryDirectory(prefix="lime-guide-data-", ignore_cleanup_errors=True)
    writers = {
        "standard": lambda folder: synthetic_guide.write_dataset(folder),
        "dead_time": lambda folder: synthetic_guide.write_dataset(folder, dead_time=True),
        "succession": lambda folder: synthetic_guide.write_dataset(folder, succession=True),
        "structure": lambda folder: synthetic_guide.write_structured_dataset(folder),
    }
    datasets = {}  # written when a shot first needs it; read only
    out.mkdir(parents=True, exist_ok=True)
    widths = {}
    try:
        for name in names:
            shot, dark, dataset, *size = SHOTS[name]
            if dataset not in datasets:
                datasets[dataset] = writers[dataset](Path(data_folder.name))
            with tempfile.TemporaryDirectory(prefix="lime-guide-settings-", ignore_cleanup_errors=True) as folder:
                fresh_start(folder)
                widths[name] = _take(app, name, shot, dark, datasets[dataset], size[0] if size else WINDOW, out)
    finally:
        data_folder.cleanup()
    return widths


def _take(app, name: str, shot, dark: bool, dataset: tuple[str, str], size: tuple[int, int], out: Path) -> int:
    """One shot in a new main window, deleted afterwards (`_close`); returns its width in points."""
    from PySide6.QtCore import Qt

    from lime_apt.app._plot_common import DARK, LIGHT, set_theme
    from lime_apt.app.main_window import MainWindow

    epos_path, rrng_path = dataset
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark if dark else Qt.ColorScheme.Light)
    set_theme(DARK if dark else LIGHT)
    window = MainWindow()
    try:
        window._light_theme_action.setChecked(not dark)
        window.resize(*size)
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        window.show()
        _settle(app)
        window._start_load(epos_path, rrng_path)
        end = time.monotonic() + 60
        while not window._datasets and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.02)
        if not window._datasets:
            raise TimeoutError("the dataset did not load")
        _wait_idle(app)
        target = shot(window)
        _settle(app)
        _wait_idle(app)
        window.resize(*size)  # a view may have asked for more room
        _settle(app, 0.6)
        path = out / f"{name}.png"
        width, height = _render(target, path)
        print(f"{path.name}: {width} x {height} px, {path.stat().st_size // 1024} KiB")
        return width // SCALE
    finally:
        _close(app, window)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", nargs="*", default=[], choices=sorted(SHOTS))
    parser.add_argument("--out", type=Path, default=IMAGES)
    args = parser.parse_args(argv)
    widths = run(args.out, args.only or list(SHOTS))
    if args.out == IMAGES:
        GUIDE.write_text(set_widths(GUIDE.read_text(encoding="utf-8"), widths), encoding="utf-8", newline="\n")
        print(f"widths set in {GUIDE.relative_to(ROOT)}; now run packaging/build_user_guide.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
