"""The maps and means as LIME shows and exports them today, for the cross-check of the colleague's
script (03_script_check.py): per measurement, the field view on the top view at the configured
pixel size (the pair of the configuration chosen in its combo box), the 3D PME view in 2D on the
top view with the same pixel size and minimum occupancy, once for PME and once for PMI, each map
written with the app's own "Export data…" (`_plot_data.export_data`); the means as the field,
multiplicity and composition views computed them. Runs the views offscreen, with the settings in a
temporary folder (the user's stored settings are not touched). Usage: uv run python 02_app_export.py [keys]"""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from common import (
    ANALYSIS,
    MEASUREMENTS,
    min_counts,
    output_dir,
    save_json,
)

from lime_apt.app._settings_common import isolate_settings


def wait(app, view, ready, timeout=600.0):
    """Process events until `ready()` and none of the view's worker threads runs, for 0.3 s."""
    from PySide6.QtCore import QThread

    deadline = time.monotonic() + timeout
    calm_since = None
    while time.monotonic() < deadline:
        app.processEvents()
        busy = any(t.isRunning() for t in view.findChildren(QThread))
        if not busy and ready():
            calm_since = calm_since or time.monotonic()
            if time.monotonic() - calm_since > 0.3:
                app.processEvents()
                return
        else:
            calm_since = None
        time.sleep(0.01)
    raise TimeoutError(f"{type(view).__name__} did not finish")


def close(app, view):
    import gc

    from PySide6.QtCore import QCoreApplication, QEvent, QThread

    for thread in view.findChildren(QThread):
        thread.wait(30_000)
    app.processEvents()
    view.close()
    view.deleteLater()
    QCoreApplication.sendPostedEvents(view, QEvent.Type.DeferredDelete)
    gc.collect()


def entry(view, title):
    from lime_apt.app._plot_export import exportable_plots

    return next(e for e in exportable_plots(view) if e.title == title)


def choose(combo, data):
    index = combo.findData(data)
    if index < 0:
        raise ValueError(f"no item {data!r}")
    combo.setCurrentIndex(index)


def main() -> None:
    isolate_settings()
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.composition import MolecularIonFraction
    from lime_apt.app import composition_view
    from lime_apt.app._plot_data import export_data
    from lime_apt.app.composition_view import CompositionView
    from lime_apt.app.field_view import FieldView
    from lime_apt.app.load_worker import Dataset, describe_source
    from lime_apt.app.multiplicity_view import MultiplicityView
    from lime_apt.app.pme_volume_view import QUANTITY_PME, QUANTITY_PMI, PmeVolumeView
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    app = QApplication.instance() or QApplication([])
    pixel = float(ANALYSIS["pixel_size"])
    element = ANALYSIS["pair"]["element"]
    minimum = min_counts()
    # the composition view keeps no result of its own: catch the one its worker delivers
    caught = {}
    original = composition_view.CompositionView._on_result

    def on_result(self, result):
        caught["result"] = result
        return original(self, result)

    composition_view.CompositionView._on_result = on_result

    keys = [a for a in sys.argv[1:] if not a.startswith("-")]
    for m in [m for m in MEASUREMENTS if not keys or m["key"] in keys]:
        folder = output_dir("app_export", m["key"])
        print(m["key"], flush=True)
        dataset = Dataset(
            name=os.path.basename(m["epos"]), epos=read_epos(m["epos"]), ranges=read_rrng(m["rrng"]),
            source=describe_source(m["epos"], m["rrng"]),
        )  # fmt: skip
        means = {}

        # field view: top view, pixel size, the configured pair on show
        view = FieldView()
        try:
            view._pixel_spin.setValue(pixel)
            choose(view._projection.view_combo, "top")
            view.show()
            view.set_dataset(dataset)
            wait(app, view, lambda view=view: view._pairs_result is not None, timeout=120)
            rows = [view.pair_row(i) for i in range(len(view._rows))]
            means["pair_rows_at_start"] = [{k: r[k] for k in ("element", "pair", "ticked", "isotopes", "warning", "notes_text")} for r in rows]
            for i, row in enumerate(rows):  # only the configured pair, ticked by hand if it is not
                if (row["element"] == element) != row["ticked"]:
                    view.set_pair_ticked(i, row["element"] == element)
            wait(app, view, lambda view=view: view._result is not None and all(p.pair.element == element for p in view._result.pairs))
            names = [view._pair_combo.itemText(i) for i in range(view._pair_combo.count())]
            index = next(i for i, name in enumerate(names) if name.startswith(f"{element} "))
            view._pair_combo.setCurrentIndex(index)
            app.processEvents()
            pf = next(p for p in view._result.pairs if p.pair.element == element)
            overall = pf.overall.result
            means.update(field=float(overall.field[0]), field_err=float(overall.field_err[0]),
                         csr=float(overall.csr[0]), n_high=int(overall.high[0]), n_low=int(overall.low[0]),
                         pair_isotopes=list(pf.pair.isotopes), pair_low=list(pf.pair.low_ranges),
                         pair_high=list(pf.pair.high_ranges), pairs_computed=[p.pair.element for p in view._result.pairs])  # fmt: skip
            export_data(entry(view, "Detector map"), folder / "field_map.csv")
        finally:
            close(app, view)

        # 3D PME view, 2D map on the top view: PME, then PMI
        view = PmeVolumeView()
        try:
            view._bin_size_spin.setValue(pixel)
            choose(view._projection.view_combo, "top")
            choose(view._display_combo, "2d")
            view.show()
            for quantity, name, threshold in ((QUANTITY_PME, "pme", minimum.pme), (QUANTITY_PMI, "pmi", minimum.pmi)):
                view._min_counts_spin.setValue(threshold)
                choose(view._quantity_combo, quantity)
                if view._dataset is None:
                    view.set_dataset(dataset)

                def shown(view=view, quantity=quantity, threshold=threshold):
                    last = view._last_map
                    return last is not None and last.quantity == quantity and last.the_map.min_counts == threshold

                wait(app, view, shown)
                export_data(entry(view, "PME map"), folder / f"{name}_map.csv")
        finally:
            close(app, view)

        view = MultiplicityView()
        try:
            view.show()
            view.set_dataset(dataset)
            wait(app, view, lambda view=view: view._last_result is not None)
            means.update(pme=float(view._last_result.pme), pme_err=float(view._last_result.pme_err))
        finally:
            close(app, view)

        caught.clear()
        view = CompositionView()
        try:
            view.show()
            view.set_dataset(dataset)
            wait(app, view, lambda: "result" in caught)
            pmi: MolecularIonFraction = caught["result"].pmi
            means.update(pmi=float(pmi.fraction), pmi_err=float(pmi.fraction_err),
                         mean_fragment_size=float(caught["result"].fragment.mean))  # fmt: skip
        finally:
            close(app, view)
        save_json(folder / "means.json", means)
        print("  ", {k: v for k, v in means.items() if isinstance(v, float)}, flush=True)
        del dataset


if __name__ == "__main__":
    main()
