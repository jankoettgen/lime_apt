"""A view gets exactly one dataset (issue #155).

The restart logic of the Interface and 3D volume tabs (`_restart_run`) tells computations apart by
their settings, not by their dataset: a view given another dataset while it computes, with the same
settings, would take the request for the new dataset for the computation still running for the old
one and show that one's result. That cannot happen in the application, because every loaded dataset
gets views of its own and each view is given its dataset once, when it is built -- also when the
same file is loaded again. This test holds the application to that rule (`set_dataset`'s docstring).
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")


def _load(app, window, epos, rrng):
    """Load through the main window as "Open" does (`LoadWorker`), and wait for the dataset."""
    import time

    before = len(window._datasets)
    window._start_load(epos, rrng)
    window._worker.wait()
    deadline = time.monotonic() + 30
    while len(window._datasets) == before:
        assert time.monotonic() < deadline, "the dataset did not arrive"
        app.processEvents()
        time.sleep(0.005)


def test_every_loaded_dataset_gets_views_of_its_own_and_each_view_its_dataset_once(tmp_path, monkeypatch):
    """Three loads -- a file, the same file again, another file --: three datasets, each with tabs and
    views of its own, and `set_dataset` called exactly once on every Interface and 3D volume view,
    with its own dataset."""
    from PySide6.QtWidgets import QWidget
    from synthetic import make_epos_file
    from test_app import _close_widget
    from test_plot_export_views import RRNG, _app, _pump_until_idle

    from lime_apt.app.interface_view import InterfaceView
    from lime_apt.app.main_window import MainWindow
    from lime_apt.app.pme_volume_view import PmeVolumeView

    calls = []  # (view, dataset), in order
    for cls in (InterfaceView, PmeVolumeView):
        original = cls.set_dataset

        def recording(self, dataset, _original=original):
            calls.append((self, dataset))
            _original(self, dataset)

        monkeypatch.setattr(cls, "set_dataset", recording)

    app = _app()
    make_epos_file(tmp_path / "a.epos", [1, 2, 3, 1, 2] * 40, seed=0)
    make_epos_file(tmp_path / "b.epos", [2, 1, 1, 3] * 40, seed=1)
    (tmp_path / "a.rrng").write_text(RRNG)
    window = MainWindow()
    try:
        for name in ("a", "a", "b"):
            _load(app, window, tmp_path / f"{name}.epos", tmp_path / "a.rrng")
        _pump_until_idle(app)

        datasets = window._datasets
        assert len(datasets) == 3 and len({id(d) for d in datasets}) == 3, "a reload is a dataset of its own"
        pages = [window._view_area.widget(i) for i in range(window._view_area.count())]
        assert len(pages) == 3
        widgets = [{id(w) for w in page.findChildren(QWidget)} for page in pages]
        for i in range(3):
            for j in range(i + 1, 3):
                assert not widgets[i] & widgets[j], f"datasets {i} and {j} share widgets"

        for page, dataset in zip(pages, datasets, strict=True):
            for cls in (InterfaceView, PmeVolumeView):
                (view,) = page.findChildren(cls)
                given = [d for v, d in calls if v is view]
                assert given == [dataset], f"{cls.__name__}: set_dataset with {len(given)} dataset(s)"
                assert view._dataset is dataset
        assert len(calls) == 6
    finally:
        _pump_until_idle(app)
        _close_widget(window)
