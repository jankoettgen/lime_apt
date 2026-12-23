"""The isosurface mode of the interface view (issue #109), in the view: the mode switch, the feature
list and its selection, the 3D items, the proxigram(s), the exports and the hint on too few valid
voxels -- and the plane mode, which must stay as it was (`test_plane_mode_worker_is_unchanged`,
against `tests/reference/interface_plane_mode.npz`, written by the code before issue #109).

The data are synthetic (`synthetic_isosurface`): spheres of higher PME in a box, written as an
.epos file (the ipp/pslep convention of `synthetic.make_epos_file`) with the ions' positions.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

import synthetic_isosurface as synth

REFERENCE = Path(__file__).resolve().parent / "reference" / "interface_plane_mode.npz"


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _wait(app, condition, timeout=60.0, what="condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            app.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {what}")


def _two_spheres(seed=1, density=4.0):
    """Two spheres of PME 0.8 (radius 9 nm, and 6 nm) in a box of PME 0.4."""
    centres = np.array([[16.3, 24.2, 24.6], [35.1, 23.8, 24.3]])
    radii = np.array([9.0, 6.0])

    def inside(p):
        return (np.linalg.norm(p[:, None, :] - centres[None], axis=2) < radii).any(axis=1)

    ions, mult, event, position = synth._events((48.0, 48.0, 48.0), inside, 0.8, 0.4, density, seed, 0.3)
    return synth.Synthetic(*ions.T, mult, event, position, centres[0], radii[0], np.array([48.0] * 3), 0.8, 0.4)


def _dataset(tmp_path, data, name="spheres"):
    """`data` as a dataset: an .epos file with its events (ipp, pslep on the first ion) and positions."""
    from synthetic import make_epos_file

    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import EPOS_DTYPE, read_epos

    sizes = np.bincount(data.event)
    path = tmp_path / f"{name}.epos"
    make_epos_file(path, sizes, seed=0)
    records = np.fromfile(path, dtype=EPOS_DTYPE)
    records["x"], records["y"], records["z"] = data.x, data.y, data.z
    records.tofile(path)
    return Dataset(name=name, epos=read_epos(path), ranges=None)


def _iso_view(min_counts=10):
    """The interface view, shown, in the isosurface mode, with settings for the synthetic data."""
    from test_app import _showing

    from lime_apt.app.interface_view import InterfaceView

    view = InterfaceView()
    view._bin_size_spin.setValue(2.0)
    view._min_counts_spin.setValue(min_counts)
    view._threshold_spin.setValue(0.6)
    view._proxigram_max_distance_spin.setValue(8.0)
    view._mode_combo.setCurrentIndex(view._mode_combo.findData("isosurface"))
    _showing(view)
    return view


def _iso_idle(view):
    from lime_apt.app.interface_view import IsoResult

    return view._running_method is None and isinstance(view._last_result, IsoResult)


def _spy_starts(view):
    """Record the kind of every computation the view starts (`_start_run`)."""
    starts = []
    original = view._start_run

    def spy(method_name, worker):
        starts.append(type(worker).__name__)
        original(method_name, worker)

    view._start_run = spy
    return starts


# -- the plane mode stays as it was -----------------------------------------------------------------


def plane_worker_arrays() -> dict:
    """`InterfaceWorker` (plane mode) on fixed synthetic data, run synchronously: every array of its
    result. Written into `REFERENCE` by the code before issue #109 (commit 99668ac)."""
    from lime_apt.app.interface_view import _FIELD_PME, PME_ONLY, InterfaceWorker

    _app()
    data = synth.sphere(seed=21, density=2.0)
    results, failures = [], []
    worker = InterfaceWorker(
        data.x, data.y, data.z, _FIELD_PME, None, None, -1, data.mult, 4.0, 5, 4.0, 0.5, None, PME_ONLY, 0.5, 20.0,
        event=data.event,
    )  # fmt: skip
    worker.finished_result.connect(results.append)
    worker.failed.connect(failures.append)
    worker.run()
    assert not failures, failures
    (r,) = results
    p = r.proxigram
    return {
        "x_edges": r.x_edges, "y_edges": r.y_edges, "z_edges": r.z_edges, "field": r.field, "idx": r.idx,
        "valid": r.valid, "lo_hi": np.array([r.lo, r.hi]), "points": r.points, "axis_counts": r.axis_counts,
        "centroid": r.plane.centroid, "normal": r.plane.normal, "rms": np.array([r.plane.rms_distance]),
        "singular_values": r.plane.singular_values, "p_edges": p.edges, "p_fraction": p.fraction,
        "p_n_ions": p.n_ions, "p_err": p.fraction_err,
    }  # fmt: skip


def test_plane_mode_worker_is_unchanged():
    """The plane mode's computation gives, bit for bit, what it gave before the isosurface mode --
    except that the normal now points to the higher side of the field (issue #110): where that is the
    other sign than the reference's, the normal is the reference's negated and the proxigram its mirror
    image (distance bins in reverse order), every number the same.

    Bit for bit on Windows, where the reference was made. Elsewhere the linear algebra library
    differs (Linux: the normal came out the reference's negated in the last bit, issue #129), so
    there every number may differ by a few units in the last place (`_PORTABLE_RTOL`)."""
    reference = np.load(REFERENCE)
    arrays = plane_worker_arrays()
    assert set(arrays) == set(reference.files)
    mirrored = bool(np.dot(arrays["normal"], reference["normal"]) < 0)
    same = np.testing.assert_array_equal if sys.platform == "win32" else _assert_portably_equal
    same(arrays["normal"], -reference["normal"] if mirrored else reference["normal"], err_msg="normal")
    mirrored_names = {"normal": lambda v: -v, "p_fraction": lambda v: v[::-1], "p_n_ions": lambda v: v[::-1],
                      "p_err": lambda v: v[::-1], "p_edges": lambda v: -v[::-1]}  # fmt: skip
    for name, values in arrays.items():
        expected = reference[name]
        if mirrored and name in mirrored_names:
            expected = mirrored_names[name](expected)
        same(values, expected, err_msg=name)


# 1e-12 relative: far below anything the plane mode's numbers could show, far above the last bit
# (2.2e-16) a different BLAS/LAPACK leaves after a few operations.
_PORTABLE_RTOL = 1e-12


def _assert_portably_equal(actual, expected, err_msg=""):
    np.testing.assert_allclose(actual, expected, rtol=_PORTABLE_RTOL, atol=0, equal_nan=True, err_msg=err_msg)


def test_plane_mode_is_the_default_and_starts_the_plane_worker(tmp_path):
    from test_app import _close_widget, _showing

    from lime_apt.app.interface_view import InterfaceResult, InterfaceView

    app = _app()
    view = InterfaceView()
    try:
        assert view._mode_combo.currentData() == "plane"
        assert not view._iso_group.is_available() and not view._feature_panel.isVisibleTo(view)
        assert view._plane_info_label.isVisibleTo(view)
        view._bin_size_spin.setValue(2.0)
        view._min_counts_spin.setValue(10)
        view._threshold_spin.setValue(0.6)
        starts = _spy_starts(view)
        _showing(view)
        view.set_dataset(_dataset(tmp_path, synth.sphere(seed=22, density=4.0)))
        _wait(app, lambda: view._running_method is None and isinstance(view._last_result, InterfaceResult))
        assert starts == ["InterfaceWorker"]
        assert view._feature_items == {}
    finally:
        _close_widget(view)


# -- the isosurface mode ----------------------------------------------------------------------------


def test_isosurface_mode_finds_the_features_and_shows_their_proxigram(tmp_path):
    from test_app import _close_widget

    from lime_apt.app.interface_view import IsoResult

    app = _app()
    view = _iso_view()
    try:
        assert view._iso_group.is_available() and view._feature_panel.isVisibleTo(view)
        for group in view.settings_groups():  # the controls of a closed group are hidden
            group.set_expanded(True, remember=False)
        assert view._iso_sigma_spin.isVisibleTo(view) and not view._sigma_spin.isVisibleTo(view)
        assert view._iso_sigma_spin.value() == 2.0 and view._sigma_spin.value() == 8.0
        assert view._margin_spin.value() == 4.0 and view._min_feature_spin.value() == 10
        starts = _spy_starts(view)
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        assert starts == ["IsoFeatureWorker"]
        result = view._last_result
        assert isinstance(result, IsoResult)
        assert [f.label for f in result.features] == [1, 2]
        big, small = result.features
        np.testing.assert_allclose(big.centroid, [16.3, 24.2, 24.6], atol=1.0)
        np.testing.assert_allclose(small.centroid, [35.1, 23.8, 24.3], atol=1.0)
        assert not big.touches_edge and not small.touches_edge
        # the table: one row per feature, all selected after a full computation
        assert view._feature_table.rowCount() == 2
        assert view._selected_labels() == (1, 2) == result.selection
        assert view._feature_table.item(0, 0).text() == "1" and view._feature_table.item(0, 7).text() == ""
        # the 3D view: one mesh per feature, visible, the plane and its points hidden
        assert set(view._feature_items) == {1, 2}
        assert all(item.visible() for item in view._feature_items.values())
        assert not view._plane_item.visible() and not view._points_item.visible()
        # the proxigram of both: the step from 0.4 outside to 0.8 inside
        proxigram = result.proxigrams.union
        centre = (proxigram.edges[:-1] + proxigram.edges[1:]) / 2
        far_in = (centre > 2) & (proxigram.n_ions > 200)
        far_out = (centre < -3) & (proxigram.n_ions > 200)
        assert far_in.any() and far_out.any()
        for mask, truth in ((far_in, 0.8), (far_out, 0.4)):
            pull = (proxigram.fraction[mask] - truth) / proxigram.fraction_err[mask]
            assert np.abs(pull).max() < 4
        x, _ = view._proxigram_curve.getData()
        assert x is not None and x.size > 10
        assert view._proxigram_plot.getAxis("bottom").labelText == "distance to surface (positive inside)"
        parameters = view.plot_parameters()
        assert parameters["Mode"] == "Isosurface"
        assert parameters["Smoothing sigma [nm]"] == 2.0 and parameters["Margin to surface [nm]"] == 4.0
        assert parameters["Features"] == "Above threshold" and parameters["Threshold"] == 0.6
        assert parameters["Minimum occupancy [ions]"] == 10 and parameters["Voxel size [nm]"] == 2.0
        assert parameters["Minimum feature size [voxels]"] == 10
        assert parameters["selected features"] == [1, 2]
    finally:
        _close_widget(view)


def test_selecting_features_recomputes_only_the_proxigram_and_colors_them(tmp_path):
    from test_app import _close_widget

    app = _app()
    view = _iso_view()
    try:
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        both = view._last_result.proxigrams.union
        starts = _spy_starts(view)
        view._feature_table.selectRow(view._row_of(2))  # the small sphere alone
        _wait(app, lambda: view._running_method is None and view._last_result.selection == (2,), what="the proxigram")
        assert starts == ["IsoProxigramWorker"]
        assert view._selected_labels() == (2,)
        small = view._last_result.proxigrams.union
        assert small.n_ions.sum() < both.n_ions.sum()
        # the selected feature in color and opaque, the other gray and translucent
        assert view._feature_items[2].opts["color"][3] == 1.0
        assert view._feature_items[1].opts["color"][3] < 0.5
        assert view._feature_table.item(view._row_of(2), 0).data(view_decoration()) is not None
        assert view._feature_table.item(view._row_of(1), 0).data(view_decoration()) is None
        # "All" selects both again
        view._select_all_button.click()
        _wait(app, lambda: view._running_method is None and view._last_result.selection == (1, 2), what="the proxigram")
        # no selection: no proxigram, a hint instead
        view._feature_table.clearSelection()
        _wait(app, lambda: view._running_method is None and view._last_result.selection == (), what="the empty selection")
        assert view._last_result.proxigrams.union is None
        assert "No feature selected" in view._proxigram_plot.titleLabel.text
    finally:
        _close_widget(view)


def view_decoration():
    from PySide6.QtCore import Qt

    return Qt.ItemDataRole.DecorationRole


def test_one_curve_per_feature_and_their_data_export(tmp_path):
    from test_app import _close_widget

    from lime_apt.app._plot_data import plot_data
    from lime_apt.app._plot_export import exportable_plots

    app = _app()
    view = _iso_view()
    try:
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        view._curve_per_feature_checkbox.setChecked(True)
        _wait(app, lambda: view._running_method is None and len(view._feature_curves) == 2, what="the curves")
        per = view._last_result.proxigrams.per_feature
        assert set(per) == {1, 2}
        # each curve over the distance to its own feature: the small sphere has fewer ions inside
        assert per[2].n_ions[per[2].edges[:-1] >= 0].sum() < per[1].n_ions[per[1].edges[:-1] >= 0].sum()
        entry = next(e for e in exportable_plots(view) if e.title == "Proxigram")
        table = plot_data(entry)
        assert table.named and [block.name for block in table.blocks] == ["selected features", "feature 1", "feature 2"]
    finally:
        _close_widget(view)


def test_more_than_six_features_get_one_curve_and_a_note(monkeypatch, tmp_path):
    from test_app import _close_widget

    from lime_apt.app import interface_view as iv

    monkeypatch.setattr(iv, "MAX_FEATURE_CURVES", 1)
    app = _app()
    view = _iso_view()
    try:
        view._curve_per_feature_checkbox.setChecked(True)
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        proxigrams = view._last_result.proxigrams
        assert proxigrams.union is not None and proxigrams.per_feature == {}
        assert "at most 1" in proxigrams.note and "at most 1" in view._proxigram_plot.titleLabel.text
        assert view._feature_curves == []
    finally:
        _close_widget(view)


def test_switching_back_to_the_plane_mode_shows_the_plane_again(tmp_path):
    from test_app import _close_widget

    from lime_apt.app.interface_view import PLANE_AXIS_LABEL, InterfaceResult

    app = _app()
    view = _iso_view()
    try:
        view.set_dataset(_dataset(tmp_path, synth.sphere(seed=23, density=4.0)))
        _wait(app, lambda: _iso_idle(view), what="the features")
        counts = view._volume_cache._entry
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("plane"))
        assert not view._feature_panel.isVisibleTo(view) and view._plane_info_label.isVisibleTo(view)
        assert all(not item.visible() for item in view._feature_items.values())
        _wait(app, lambda: view._running_method is None and isinstance(view._last_result, InterfaceResult))
        assert view._volume_cache._entry is counts  # the same counts: nothing counted again
        assert view._feature_items == {} and view._feature_curves == []
        assert view._points_item.visible()
        assert view._proxigram_plot.getAxis("bottom").labelText == PLANE_AXIS_LABEL
        assert view.plot_parameters()["Mode"] == "Plane" and "fitted plane" in view.plot_parameters()
    finally:
        _close_widget(view)


def test_too_few_valid_voxels_are_named_in_the_warning(tmp_path):
    from test_app import _close_widget

    app = _app()
    view = _iso_view(min_counts=60)  # about 32 ions per 2 nm voxel: almost none counts
    try:
        view.set_dataset(_dataset(tmp_path, synth.sphere(seed=24, density=4.0)))
        _wait(app, lambda: _iso_idle(view), what="the result")
        assert view._warning_label.isVisibleTo(view)
        assert "of the specimen's voxels count" in view._warning_label.text()
        view._min_counts_spin.setValue(10)
        _wait(app, lambda: _iso_idle(view) and view._last_result.features, what="the features")
        assert not view._warning_label.isVisibleTo(view)
    finally:
        _close_widget(view)


def test_feature_table_and_surface_export(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from test_app import _close_widget

    from lime_apt.app import _plot_export

    app = _app()
    view = _iso_view()
    try:
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        result = view._last_result
        # the table, through the dialog of the data export
        table_path = tmp_path / "features.csv"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(table_path), "CSV (*.csv)")))
        monkeypatch.setattr(_plot_export, "remember_export_dir", lambda directory: None)
        view._export_table_button.click()
        text = table_path.read_text(encoding="utf-8")
        assert "# [Table]" in text and "# title = Features" in text and "# Mode = Isosurface" in text
        assert "# Threshold = 0.6" in text and "# Margin to surface [nm] = 4.0" in text
        body = [line for line in text.splitlines() if not line.startswith("#")]
        assert body[0].startswith("feature,voxels,volume [nm³],ions,centroid x [nm]")
        assert len(body) == 1 + len(result.features)
        # the surface of the selected features only
        view._feature_table.selectRow(view._row_of(2))
        _wait(app, lambda: view._running_method is None and view._last_result.selection == (2,))
        ply_path = tmp_path / "surface.ply"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(ply_path), "PLY (*.ply)")))
        view._on_export_selected_surfaces()
        header, body = ply_path.read_bytes().split(b"end_header\n", 1)
        header = header.decode("ascii")
        assert "comment Threshold = 0.6" in header and "comment Features = Above threshold" in header
        assert "comment Margin to surface [nm] = 4.0" in header and "comment features = 2 " in header
        assert "comment Smoothing sigma [nm] = 2.0" in header and "comment Voxel size [nm] = 2.0" in header
        sub = result.mesh.select([2])
        assert f"element face {sub.faces.shape[0]}" in header
        faces = np.frombuffer(body[sub.vertices.shape[0] * 12 :], dtype=[("n", "u1"), ("i", "<i4", 3), ("feature", "<i4")])
        assert set(faces["feature"].tolist()) == {2}
    finally:
        _close_widget(view)


def _settled_table_width(app, view, width):
    """Resize the view to `width` and wait until the splitter has given the feature table its width."""
    view.resize(width, 900)
    last, same = -1, 0
    for _ in range(400):
        app.processEvents()
        now = view._feature_table.viewport().width()
        same = same + 1 if now == last else 0
        last = now
        if same >= 15:
            break
        time.sleep(0.01)
    assert view.width() == width, f"the view is {view.width()} px wide, not {width}"
    return last


def _feature_headers_and_sorts(table, view):
    """Every state the test checks: both headers of the last column, every column sorted either way."""
    from PySide6.QtCore import Qt

    for inside in ("PME", "conc."):
        view._set_feature_headers(inside)
        for column in range(table.columnCount()):
            for order in (Qt.SortOrder.AscendingOrder, Qt.SortOrder.DescendingOrder):
                table.sortItems(column, order)
                yield inside, column, order


@pytest.mark.parametrize("view_width", [1400, 1282])
def test_the_feature_table_needs_no_horizontal_scroll_bar_at_1400_px(tmp_path, view_width):
    """1400 px is the view on its own (as the settings and window-size reports measured it) and the
    view inside a 1400 px window (1282 px: the main window's left column takes 118). Every column is
    there at once, whichever column is sorted (the marker of the sorted column adds to its header)
    and with either header of the last column (PME or concentration). Equally strict on every
    platform (issue #149): the split gives the table what its columns need in the font in use."""
    from test_app import _close_widget

    app = _app()
    view = _iso_view()
    try:
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        table = view._feature_table
        header = table.horizontalHeader()
        assert table.rowCount() == 2 and table.columnCount() == 9
        for inside, column, order in _feature_headers_and_sorts(table, view):
            room = _settled_table_width(app, view, view_width)
            assert header.length() <= room, (
                f"{inside}, sorted by column {column} {order.name}: the columns need {header.length()} px, "
                f"the table has {room} (view {view_width} px)"
            )
            assert table.horizontalScrollBar().maximum() == 0
            assert not table.horizontalScrollBar().isVisible()
    finally:
        _close_widget(view)


def _share_split(splitter):
    """The split of the 3D image and the side panel 4 : 2, as the splitter's stretch factors gave it
    before issue #149 (measured: 652 : 326 of 978 px, 919 : 459 of 1378)."""
    total = sum(splitter.sizes())
    other = round(total * 4 / 6)
    return [other, total - other]


def test_in_a_narrow_view_the_table_gets_its_columns_and_the_3d_image_the_rest(tmp_path):
    """Issue #149: at 1000 px the 4 : 2 share left the table 326 px for columns of 398 (Windows) or
    more (other fonts). The first split gives the side panel what the columns need, in every state of
    the headers, and the 3D image what is left -- more than its minimum."""
    from test_app import _close_widget

    from lime_apt.app._gl_volume_common import GL_VIEW_MIN_WIDTH

    app = _app()
    view = _iso_view()
    try:
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        table, splitter = view._feature_table, view._gl_holder.parentWidget()
        header = table.horizontalHeader()
        for inside, column, order in _feature_headers_and_sorts(table, view):
            room = _settled_table_width(app, view, 1000)
            assert header.length() <= room, f"{inside}, column {column} {order.name}: {header.length()} > {room}"
            assert table.horizontalScrollBar().maximum() == 0
            gl, side = splitter.sizes()
            assert side > _share_split(splitter)[1] and gl >= GL_VIEW_MIN_WIDTH
    finally:
        _close_widget(view)


def test_where_the_columns_fit_the_split_is_four_to_two_as_before(tmp_path):
    """The plane mode (no table) and a view wide enough for the columns keep the split of before."""
    from test_app import _close_widget

    app = _app()
    view = _iso_view()
    try:
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        splitter = view._gl_holder.parentWidget()
        _settled_table_width(app, view, 1400)
        header, table = view._feature_table.horizontalHeader(), view._feature_table
        if header.length() + 2 * table.frameWidth() + table.verticalScrollBar().sizeHint().width() <= _share_split(splitter)[1]:
            assert splitter.sizes() == _share_split(splitter)
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("plane"))
        for width in (1000, 1282, 1400):
            _settled_table_width(app, view, width)
            assert splitter.sizes() == _share_split(splitter), width
    finally:
        _close_widget(view)


@pytest.mark.parametrize("how", ["dragged", "restored"])
def test_a_split_the_user_chose_stays_as_it_is(tmp_path, how):
    """A divider moved by hand, or a split restored from the settings, is the user's: neither a new
    sort order nor a new result widens the table again, though it then scrolls (issue #149)."""
    from PySide6.QtCore import Qt
    from test_app import _close_widget
    from test_app_settings import _splitter_state

    from lime_apt.app._splitter_common import minimum_extent, restore_splitter_state

    app = _app()
    view = _iso_view()
    try:
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        table, splitter = view._feature_table, view._gl_holder.parentWidget()
        _settled_table_width(app, view, 1282)
        total = sum(splitter.sizes())
        narrow = max(300, minimum_extent(splitter.widget(1), Qt.Orientation.Horizontal) + 10)  # narrower than the columns
        chosen = [total - narrow, narrow]
        if how == "dragged":
            splitter.setSizes(chosen)
            splitter.splitterMoved.emit(chosen[0], 1)  # what a drag of the handle sends
        else:
            assert restore_splitter_state(splitter, _splitter_state(chosen))
        _settled_table_width(app, view, 1282)
        assert splitter.sizes() == chosen
        table.sortItems(3, Qt.SortOrder.DescendingOrder)
        view._set_feature_headers("conc.")
        view._recompute()
        _wait(app, lambda: _iso_idle(view), what="the recomputed features")
        _settled_table_width(app, view, 1282)
        assert splitter.sizes() == chosen
        assert table.horizontalScrollBar().maximum() > 0  # the user's narrow table scrolls
    finally:
        _close_widget(view)


def test_an_interface_split_saved_before_issue_149_gives_way_to_the_columns(tmp_path):
    """A split stored by the program as it laid the view out then (a 4 : 2 share, 326 px for columns of
    398) is discarded on loading, once; the view takes the columns' width as without a stored split
    (the main window does this for every new dataset; its own test is in `test_app_settings`)."""
    from test_app import _close_widget
    from test_app_settings import _splitter_state

    from lime_apt.app._settings_common import (
        discard_splits_before_issue_149,
        make_settings,
        view_splitter_key,
    )
    from lime_apt.app._splitter_common import restore_splitter_state

    app = _app()
    settings = make_settings()
    settings.setValue(view_splitter_key("InterfaceView", 0), _splitter_state([652, 326]))
    settings.sync()
    discard_splits_before_issue_149(settings)
    view = _iso_view()
    try:
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        table, splitter = view._feature_table, view._gl_holder.parentWidget()
        assert not restore_splitter_state(splitter, settings.value(view_splitter_key("InterfaceView", 0)))
        room = _settled_table_width(app, view, 1000)
        assert table.horizontalHeader().length() <= room
        assert table.horizontalScrollBar().maximum() == 0
    finally:
        _close_widget(view)


def test_the_feature_table_still_sorts_and_names_the_sorted_column(tmp_path):
    """Without Qt's sort indicator (it reserves room in every header) the sorted column's header
    carries an arrow of its own; a click on a header sorts, a second click reverses."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from test_app import _close_widget

    app = _app()
    view = _iso_view()
    try:
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        table = view._feature_table
        header = table.horizontalHeader()
        assert not header.isSortIndicatorShown()
        names = lambda: [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
        assert names()[0].endswith("▲") and not any(n.endswith(("▲", "▼")) for n in names()[1:])  # No., ascending
        voxels = 1
        point = QPoint(header.sectionViewportPosition(voxels) + 5, header.height() // 2)
        QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, pos=point)
        assert names()[voxels].endswith("▲") and not names()[0].endswith(("▲", "▼"))
        ascending = [int(table.item(r, voxels).text()) for r in range(table.rowCount())]
        assert ascending == sorted(ascending)
        QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, pos=point)
        assert names()[voxels].endswith("▼")
        descending = [int(table.item(r, voxels).text()) for r in range(table.rowCount())]
        assert descending == sorted(descending, reverse=True) and descending != ascending
        # the headers carry what the short texts leave out
        for column in range(table.columnCount()):
            assert table.horizontalHeaderItem(column).toolTip(), names()[column]
        assert "nm" in table.horizontalHeaderItem(4).toolTip() and "nm³" in table.horizontalHeaderItem(2).toolTip()
        # a new result is sorted by number again, and the one arrow is on that column
        view._recompute()
        _wait(app, lambda: _iso_idle(view), what="the recomputed features")
        assert names()[0].endswith("▲") and sum(n.endswith(("▲", "▼")) for n in names()) == 1
    finally:
        _close_widget(view)


# -- cancel and restart (`_restart_run`) -----------------------------------------------------------


def _gate(monkeypatch, module, name):
    """Hold `module.name` (called on the worker's thread) until released; returns (entered, release)."""
    import threading

    entered, release = threading.Event(), threading.Event()
    original = getattr(module, name)

    def gated(*args, **kwargs):
        entered.set()
        release.wait(30)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, gated)
    return entered, release


def test_cancel_of_the_feature_computation_shows_and_stores_nothing(tmp_path, monkeypatch):
    from test_app import _close_widget

    from lime_apt.app import interface_view as iv

    app = _app()
    entered, release = _gate(monkeypatch, iv, "find_features")
    view = _iso_view()
    try:
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, entered.is_set, what="the features to start")
        assert not view._feature_table.isEnabled()  # its rows are those of the result on display
        view.stale_hint.request_cancel()
        release.set()
        _wait(app, lambda: view._running_method is None, what="the computation to stop")
        assert view._last_result is None and view._volume_cache._entry is None
        assert view._feature_table.rowCount() == 0 and view._feature_items == {}
    finally:
        release.set()
        _close_widget(view)


def test_cancel_of_a_proxigram_after_a_new_selection_restores_the_selection_shown(tmp_path, monkeypatch):
    from test_app import _close_widget

    from lime_apt.app import interface_view as iv

    app = _app()
    view = _iso_view()
    try:
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        shown = view._last_result.proxigrams
        entered, release = _gate(monkeypatch, iv, "_build_iso_proxigrams")
        view._feature_table.selectRow(view._row_of(2))
        _wait(app, entered.is_set, what="the proxigram to start")
        assert view._feature_table.isEnabled()  # only the proxigram runs: the selection may change
        view.stale_hint.request_cancel()
        release.set()
        _wait(app, lambda: view._running_method is None, what="the proxigram to stop")
        assert view._selected_labels() == (1, 2) == view._last_result.selection
        assert view._last_result.proxigrams is shown
        assert view._feature_items[1].opts["color"][3] == 1.0  # both colored again
    finally:
        _close_widget(view)


def test_a_new_selection_while_the_proxigram_runs_restarts_it_once(tmp_path, monkeypatch):
    from test_app import _close_widget

    from lime_apt.app import interface_view as iv

    app = _app()
    view = _iso_view()
    try:
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        entered, release = _gate(monkeypatch, iv, "_build_iso_proxigrams")
        starts = _spy_starts(view)
        view._feature_table.selectRow(view._row_of(2))
        _wait(app, entered.is_set, what="the proxigram to start")
        view._feature_table.selectRow(view._row_of(1))
        release.set()
        _wait(app, lambda: view._running_method is None and view._last_result.selection == (1,), what="the restart")
        assert starts == ["IsoProxigramWorker", "IsoProxigramWorker"]
        assert view._selected_labels() == (1,)
    finally:
        _close_widget(view)


def test_the_selected_surfaces_are_seen_through_the_volume(tmp_path):
    """The feature meshes are drawn before the volume (as the axis rods): with the volume shown at
    the default opacity, hiding them changes the picture. Drawn after it (the order they were added
    in), they failed the depth test against the volume's slices and were not to be seen."""
    from PySide6.QtGui import QImage
    from test_app import _close_widget

    def pixels(image):
        image = image.convertToFormat(QImage.Format.Format_RGB32)
        raw = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
        return raw[:, : image.width() * 4].reshape(image.height(), image.width(), 4)[:, :, :3].astype(int)

    app = _app()
    view = _iso_view()
    try:
        view.resize(1000, 700)
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        assert view._show_volume_checkbox.isChecked()  # the volume is shown by default (below)
        assert view._volume_item.visible()
        with_surfaces = pixels(view._gl_view.grabFramebuffer())
        for item in view._feature_items.values():
            item.setVisible(False)
        without = pixels(view._gl_view.grabFramebuffer())
        changed = (np.abs(with_surfaces - without).sum(axis=2) > 60).mean()
        # measured: 0.0 when drawn after the volume, 0.019 before it (the spheres cover about 2 % of it)
        assert changed > 0.01, f"{changed:.4f} of the picture changes with the surfaces"
    finally:
        _close_widget(view)


# -- the PME volume in the isosurface mode ----------------------------------------------------------


def _open_display_group(view):
    for group in view.settings_groups():
        group.set_expanded(True, remember=False)


def test_the_pme_volume_is_shown_in_the_isosurface_mode_until_it_is_switched_off(tmp_path):
    """The volume may veil the surfaces; in the isosurface mode it is on by default (issue #109, the
    default reversed after a test), with a remembered switch "Show PME volume" in the Display group
    that clears the surfaces; the plane mode shows it as always, whatever the switch says."""
    from test_app import _close_widget

    app = _app()
    view = _iso_view()
    try:
        _open_display_group(view)
        box = view._show_volume_checkbox
        assert box.text() == "Show PME volume" and box.isChecked() and box.isVisibleTo(view)
        (display,) = [group for group in view.settings_groups() if group.key == "display"]
        assert display.body.isAncestorOf(box)  # in the Display group
        assert view._volume_item.visible()  # shown before any result: the switch is on
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        assert view._volume_item.visible() and set(view._feature_items) == {1, 2}
        box.setChecked(False)
        assert not view._volume_item.visible()
        box.setChecked(True)
        assert view._volume_item.visible()
        # the plane mode: the volume as before, the switch not there (it is of the isosurface mode)
        box.setChecked(False)
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("plane"))
        _wait(app, lambda: view._running_method is None and not view._is_isosurface())
        assert view._volume_item.visible() and not box.isVisibleTo(view)
        box.setChecked(True)  # (not reachable by the user in this mode; the volume stays)
        assert view._volume_item.visible()
        box.setChecked(False)
        assert view._volume_item.visible()
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("isosurface"))
        _wait(app, lambda: _iso_idle(view), what="the features again")
        assert not view._volume_item.visible() and box.isVisibleTo(view)  # the switch is off: still honored
    finally:
        _close_widget(view)


def test_the_volume_switch_is_remembered_and_reset_with_the_settings():
    from test_app import _close_widget

    app = _app()
    view = _iso_view()
    try:
        settings = view._view_settings
        assert settings.default("iso_show_volume") is True
        view._show_volume_checkbox.setChecked(False)
        assert settings.value("iso_show_volume") is False
    finally:
        _close_widget(view)
    view = _iso_view()  # built again: the stored value is applied
    try:
        assert not view._show_volume_checkbox.isChecked() and not view._volume_item.visible()
        view._view_settings.reset()
        _wait(app, lambda: view._running_method is None, what="the reset")
        assert view._show_volume_checkbox.isChecked()
        assert not view._is_isosurface() and view._volume_item.visible()  # the reset is in the plane mode
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("isosurface"))
        _wait(app, lambda: view._running_method is None, what="the mode")
        assert view._volume_item.visible()  # back in the isosurface mode the default is shown
    finally:
        _close_widget(view)


def test_the_display_summary_names_the_volume_when_it_is_hidden():
    from test_app import _close_widget

    view = _iso_view()
    try:
        texts = lambda: {part.text: part.changed for part in view._display_summary()}  # fmt: skip
        assert not any("volume" in text for text in texts()), texts()  # the default is not worth a word
        view._show_volume_checkbox.setChecked(False)
        hidden = [(text, changed) for text, changed in texts().items() if "volume" in text]
        assert hidden == [("PME volume hidden", True)], texts()
    finally:
        _close_widget(view)


def test_without_the_volume_nothing_veils_the_surfaces(tmp_path):
    """Measured on the synthetic spheres at the default opacity: with the volume shown most of the
    picture is veiled (the box of the field), without it only the axes and the surfaces are drawn,
    and the surfaces are as visible as before."""
    from PySide6.QtGui import QImage
    from test_app import _close_widget

    def pixels(image):
        image = image.convertToFormat(QImage.Format.Format_RGB32)
        raw = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
        return raw[:, : image.width() * 4].reshape(image.height(), image.width(), 4)[:, :, :3].astype(int)

    app = _app()
    view = _iso_view()
    try:
        view.resize(1000, 700)
        view.set_dataset(_dataset(tmp_path, _two_spheres()))
        _wait(app, lambda: _iso_idle(view), what="the features")
        view._show_axes_checkbox.setChecked(False)
        view._show_direction_checkbox.setChecked(False)  # the arrows are drawn like the surfaces
        view._show_volume_checkbox.setChecked(False)  # the volume is shown by default; `veiled` switches it
        for item in view._feature_items.values():
            item.setVisible(False)

        def veiled(volume):
            view._show_volume_checkbox.setChecked(volume)
            picture = pixels(view._gl_view.grabFramebuffer())
            background = picture[2, 2]
            return (np.abs(picture - background).sum(axis=2) > 12).mean(), picture

        shown, _ = veiled(True)
        hidden, empty = veiled(False)
        assert shown > 0.05, f"{shown:.4f} of the picture is veiled with the volume shown"
        assert hidden < 0.002, f"{hidden:.4f} of the picture is not background without the volume and the axes"
        for item in view._feature_items.values():
            item.setVisible(True)
        surfaces = pixels(view._gl_view.grabFramebuffer())
        assert (np.abs(surfaces - empty).sum(axis=2) > 60).mean() > 0.01
    finally:
        _close_widget(view)


# -- the selection survives a new computation -------------------------------------------------------


def _computed(app, tmp_path):
    """A view with the two spheres computed (features 1 and 2, both selected)."""
    view = _iso_view()
    view.set_dataset(_dataset(tmp_path, _two_spheres()))
    _wait(app, lambda: _iso_idle(view), what="the features")
    assert view._selected_labels() == (1, 2)
    return view


def _select_only(app, view, label):
    view._feature_table.selectRow(view._row_of(label))
    _wait(app, lambda: view._running_method is None and view._last_result.selection == (label,), what="the proxigram")
    assert view._selected_labels() == (label,)


def _recomputed(app, view, change):
    """Run `change()` (it starts a full computation) and wait for the result it brings."""
    before = view._last_result
    change()
    _wait(app, lambda: _iso_idle(view) and view._last_result is not before, what="the new features")
    return view._last_result


def _hint(view):
    return view._warning_label.text() if view._warning_label.isVisibleTo(view) else ""


def test_a_selected_feature_stays_selected_when_the_threshold_changes(tmp_path):
    from test_app import _close_widget

    app = _app()
    view = _computed(app, tmp_path)
    try:
        _select_only(app, view, 2)
        starts = _spy_starts(view)
        result = _recomputed(app, view, lambda: view._threshold_spin.setValue(0.62))
        assert starts == ["IsoFeatureWorker"]  # one computation: the proxigram is that of the selection
        assert [f.label for f in result.features] == [1, 2]
        assert view._selected_labels() == (2,) == result.selection
        assert result.proxigrams.union is not None and not result.proxigrams.per_feature
        assert set(view._feature_colors()) == {2}  # only feature 2 is colored in the 3D view and the table
        assert "no longer found" not in _hint(view)
        # the proxigram is that of feature 2 alone, not of both: fewer ions than with both selected
        only_two = int(result.proxigrams.union.n_ions.sum())
        view._select_labels((1, 2))
        view._recompute_proxigram()
        _wait(app, lambda: view._running_method is None and view._last_result.selection == (1, 2))
        assert only_two < int(view._last_result.proxigrams.union.n_ions.sum())
    finally:
        _close_widget(view)


def test_all_selected_stays_all_selected(tmp_path):
    from test_app import _close_widget

    app = _app()
    view = _computed(app, tmp_path)
    try:
        result = _recomputed(app, view, lambda: view._threshold_spin.setValue(0.62))
        assert view._selected_labels() == tuple(f.label for f in result.features) == (1, 2)
        assert "no longer found" not in _hint(view)
    finally:
        _close_widget(view)


def test_the_selection_follows_the_centroid_when_the_voxel_size_changes(tmp_path):
    from test_app import _close_widget

    app = _app()
    view = _computed(app, tmp_path)
    try:
        _select_only(app, view, 2)
        old_centroid = view._last_result.features[1].centroid.copy()
        result = _recomputed(app, view, lambda: view._bin_size_spin.setValue(3.0))
        assert result.grid.bin_size == 3.0
        (label,) = view._selected_labels()
        np.testing.assert_allclose(result.features[label - 1].centroid, old_centroid, atol=1.5)
        assert view._selected_labels() == result.selection and "no longer found" not in _hint(view)
    finally:
        _close_widget(view)


@pytest.mark.parametrize(("selected", "text"), [((2,), "1 selected feature no longer found"), ((1, 2), None)])
def test_a_selected_feature_that_is_gone_is_said_so(tmp_path, selected, text):
    """The minimum feature size is raised above the small sphere's size (about 110 voxels at 2 nm)."""
    from test_app import _close_widget

    app = _app()
    view = _computed(app, tmp_path)
    try:
        if selected == (2,):
            _select_only(app, view, 2)
        result = _recomputed(app, view, lambda: view._min_feature_spin.setValue(250))
        assert [f.label for f in result.features] == [1]
        if text is None:  # everything was selected: what there is now is selected, nothing to report
            assert view._selected_labels() == (1,) and "no longer found" not in _hint(view)
        else:
            assert view._selected_labels() == () == result.selection
            assert text in _hint(view)
            assert result.proxigrams.union is None and "No feature selected" in result.proxigrams.note
            # the hint goes when the user chooses something
            view._feature_table.selectRow(0)
            _wait(app, lambda: view._running_method is None and view._last_result.selection == (1,))
            assert "no longer found" not in _hint(view)
    finally:
        _close_widget(view)


def test_the_other_side_of_the_threshold_starts_with_everything_selected(tmp_path):
    from test_app import _close_widget

    app = _app()
    view = _computed(app, tmp_path)
    try:
        _select_only(app, view, 2)
        result = _recomputed(app, view, lambda: view._side_combo.setCurrentIndex(view._side_combo.findData("below")))
        assert result.side == "below" and view._selected_labels() == tuple(f.label for f in result.features)
        assert "no longer found" not in _hint(view)
    finally:
        _close_widget(view)


def test_a_new_dataset_starts_with_everything_selected(tmp_path):
    from test_app import _close_widget

    app = _app()
    view = _computed(app, tmp_path)
    try:
        _select_only(app, view, 2)
        before = view._last_result
        view.set_dataset(_dataset(tmp_path, _two_spheres(seed=2), name="other"))
        _wait(app, lambda: _iso_idle(view) and view._last_result is not before, what="the other dataset")
        assert view._selected_labels() == tuple(f.label for f in view._last_result.features) == (1, 2)
    finally:
        _close_widget(view)


def test_a_selection_made_in_the_plane_mode_in_between_is_not_carried(tmp_path):
    """Isosurface -> plane -> isosurface: the features of the first run are not the base of the
    third (the plane result was shown in between): everything is selected again."""
    from test_app import _close_widget

    app = _app()
    view = _computed(app, tmp_path)
    try:
        _select_only(app, view, 2)
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("plane"))
        _wait(app, lambda: view._running_method is None and not view._is_isosurface())
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("isosurface"))
        _wait(app, lambda: _iso_idle(view) and view._running_method is None)
        assert view._selected_labels() == (1, 2)
    finally:
        _close_widget(view)
