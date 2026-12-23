"""Tests for the successor matrix view (`lime_apt.app.succession_view`, issue #50).

The data are built here so the answer is known: a long sequence of single events of three
species (Fe, O, Al) with random positions and gaps, in which after an Fe, with some probability,
the next event is an O within half a millimetre and one to three pulses later. The matrix must
show that, with the right sign, in the cell of row Fe and column O and in no other.
"""

from __future__ import annotations

import numpy as np
import pytest
from gui_helpers import show_at
from synthetic import EPOS_DTYPE
from test_app import (
    _close_widget,
    _count_calls,
    _settle_layout,
    _wait_until_idle,
    _with_theme,
)

pytest.importorskip("PySide6")

# Mass per species; the range file below has one range of +-0.5 Da around each.
SPECIES_MASS = {"Fe": 54.5, "O": 15.5, "Al": 27.0}
RRNG = """\
[Ions]
Number=3
Ion1=Fe
Ion2=O
Ion3=Al

[Ranges]
Number=3
Range1=54.0000 55.0000 Vol:0.01669 Fe:1 Color:00FFFF
Range2=15.0000 16.0000 Vol:0.01000 O:1 Color:FF0000
Range3=26.5000 27.5000 Vol:0.01000 Al:1 Color:00FF00
"""
RRNG_OTHER = """\
[Ions]
Number=2
Ion1=Fe
Ion2=O

[Ranges]
Number=2
Range1=54.0000 55.0000 Vol:0.01669 Fe:1 Color:00FFFF
Range2=15.0000 16.0000 Vol:0.01000 O:1 Color:FF0000
"""


RRNG_OVERLAP = RRNG.replace("Number=3\nIon1", "Number=4\nIon1").replace(
    "Ion3=Al\n", "Ion3=Al\nIon4=Ni\n"
).replace("Range3=26.5000 27.5000 Vol:0.01000 Al:1 Color:00FF00\n", "Range3=26.5000 27.5000 Vol:0.01000 Al:1 Color:00FF00\nRange4=54.5000 55.5000 Vol:0.01000 Ni:1 Color:0000FF\n")
# Fe 54-55 and Ni 54.5-55.5 overlap: a mass of 54.75 is ambiguous (-2)


def _write_epos(path, n_events=20000, seed=0, planted=0.4, p_rare=0.0, never_fe_after_al=False, p_ambiguous=0.0):
    """Single events only. Species Fe 0.4, O 0.3, Al 0.3 (a fraction `p_rare` of all events a
    fourth species, outside every range: "unranged"). With probability `planted` the event after
    an Fe is an O within 0.5 mm of it, 1-3 pulses later. `never_fe_after_al`: no Fe ever follows an
    Al, so Al -> Fe is a cell with no pairs while Fe -> Al has many. Returns the species per event."""
    rng = np.random.default_rng(seed)
    kind = rng.choice(3, size=n_events, p=[0.4, 0.3, 0.3])  # 0 Fe, 1 O, 2 Al
    if never_fe_after_al:
        for k in range(1, n_events):
            if kind[k - 1] == 2 and kind[k] == 0:
                kind[k] = 1
    after_fe = np.flatnonzero((kind[:-1] == 0) & (rng.random(n_events - 1) < planted)) + 1
    after_fe = after_fe[~np.isin(after_fe - 1, after_fe)]
    kind[after_fe] = 1
    mass = np.array([SPECIES_MASS["Fe"], SPECIES_MASS["O"], SPECIES_MASS["Al"]])[kind]
    if p_rare:
        rare = rng.random(n_events) < p_rare
        mass = np.where(rare, 100.0, mass)
    if p_ambiguous:
        mass = np.where(rng.random(n_events) < p_ambiguous, 54.75, mass)
    radius = 30 * np.sqrt(rng.random(n_events))
    phi = 2 * np.pi * rng.random(n_events)
    x, y = radius * np.cos(phi), radius * np.sin(phi)
    ang = 2 * np.pi * rng.random(after_fe.size)
    rad = 0.5 * rng.random(after_fe.size)
    x[after_fe] = x[after_fe - 1] + rad * np.cos(ang)
    y[after_fe] = y[after_fe - 1] + rad * np.sin(ang)
    pslep = rng.geometric(0.02, n_events)
    pslep[after_fe] = rng.integers(1, 4, after_fe.size)
    records = np.zeros(n_events, dtype=EPOS_DTYPE)
    records["m_n"] = mass
    records["det_x"], records["det_y"] = x, y
    records["pslep"] = pslep
    records["ipp"] = 1
    records.tofile(path)
    return kind


def _setup(tmp_path, rrng=RRNG, **epos_kwargs):
    """(app, dataset, view) with the view's "Min. single events" at 100 (every species a class)."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.succession_view import SuccessionView
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    app = QApplication.instance() or QApplication([])
    epos_path = tmp_path / "succession.epos"
    rrng_path = tmp_path / "succession.rrng"
    _write_epos(epos_path, **epos_kwargs)
    rrng_path.write_text(rrng)
    dataset = Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=read_rrng(rrng_path))
    view = SuccessionView()
    view._min_singles_spin.setValue(100)
    return app, dataset, view


def _start(app, dataset, view):
    """Show the view and give it the dataset: it computes from its first showing on, so a view
    that is not shown computes nothing."""
    show_at(view, view.width(), view.height())
    view.set_dataset(dataset)
    _wait_until_idle(app, view)
    assert view._result is not None


def _cell(view, a, b):
    """(row, column) of predecessor `a` and successor `b` by class name."""
    names = view._result.class_names
    return names.index(a), names.index(b)


def _open_gate():
    """A gate that lets its call through at once (`_count_calls` waits for each call's gate)."""
    import threading

    gate = threading.Event()
    gate.set()
    return gate


def _set_combo(combo, key):
    combo.setCurrentIndex(combo.findData(key))


def _shown(view):
    """The matrix as drawn, in rows (predecessor) and columns (successor): the image is stored
    as image[x, y] = image[column, row]."""
    return np.array(view._matrix_image.image, copy=True).T


def test_planted_pair_shows_in_its_row_and_column_and_nowhere_else(tmp_path):
    """The matrix is not transposed: a planted Fe -> O (predecessor Fe, successor O) is in the cell
    of row Fe and column O of the values, in the image at x = column, y = row, and under the
    mouse at that cell; O -> Fe is not highlighted."""
    from PySide6.QtCore import QPointF

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        row, column = _cell(view, "Fe", "O")
        assert row != column
        result = view._result
        excess = result.d_lt2.excess
        assert excess[row, column] > 0.3
        others = np.delete(excess.ravel(), row * len(excess) + column)
        assert np.all(others < 0.05)  # one cell, nothing else (the planted pairs are 1 in 14 of Fe -> O)

        shown = _shown(view)
        assert shown[row, column] == pytest.approx(excess[row, column])
        assert shown[column, row] == pytest.approx(excess[column, row])
        assert abs(excess[column, row]) < 0.05  # the reverse order is not the planted one
        # The image, as pyqtgraph stores it (image[x, y]): x is the successor.
        assert view._matrix_image.image[column, row] == pytest.approx(excess[row, column])

        # Under the mouse: the cell center of (row, column) is that cell, and only that.
        view_box = view._matrix_plot.getViewBox()
        scene = view_box.mapViewToScene(QPointF(column, row))
        assert view.cell_at(scene) == (row, column)
        assert view.cell_at(view_box.mapViewToScene(QPointF(row, column))) == (column, row)
        assert view.cell_at(view_box.mapViewToScene(QPointF(len(excess) + 1, 0))) is None

        # Axes: predecessor down, successor across.
        assert view._matrix_plot.getAxis("left").labelText == "predecessor"
        assert view._matrix_plot.getAxis("bottom").labelText == "successor"
        assert view._matrix_plot.getViewBox().yInverted()
    finally:
        _close_widget(view)


def test_the_color_scale_is_centered_on_the_baseline_or_on_zero(tmp_path):
    """Excess: symmetric about the baseline excess of the quantity (what every cell carries), not
    about zero. z and the direction difference: about 0."""
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        result = view._result
        for quantity in ("d_lt2", "d_lt5", "gap", "next", "count"):
            _set_combo(view._quantity_combo, quantity)
            baseline = result.baseline[quantity].excess
            scale, center = view._color_levels.scale()
            assert scale == "symmetric" and center == pytest.approx(baseline)
            lo, hi = view._color_levels.levels()
            assert (lo + hi) / 2 == pytest.approx(baseline, abs=1e-9)
            assert hi - baseline == pytest.approx(baseline - lo)
        # the baseline of P(< 2 mm) is not near zero in this data (the planted pairs) -- the center follows it
        _set_combo(view._quantity_combo, "d_lt2")
        assert abs(result.baseline["d_lt2"].excess) > 0.01
        assert view._color_levels.scale()[1] == pytest.approx(result.baseline["d_lt2"].excess)

        _set_combo(view._show_combo, "z")
        assert view._color_levels.scale()[1] == 0.0
        lo, hi = view._color_levels.levels()
        assert (lo + hi) / 2 == pytest.approx(0.0, abs=1e-9)
        _set_combo(view._show_combo, "excess")
        assert view._color_levels.scale()[1] == pytest.approx(result.baseline["d_lt2"].excess)
        view._direction_check.setChecked(True)
        assert view._color_levels.scale()[1] == 0.0
        lo, hi = view._color_levels.levels()
        assert (lo + hi) / 2 == pytest.approx(0.0, abs=1e-9)
        # the baseline is written above the matrix, for the quantity shown
        assert view._baseline_label.text().startswith("Baseline of successive events, P(< 2 mm)")
        _set_combo(view._quantity_combo, "gap")
        assert view._baseline_label.text().startswith("Baseline of successive events, Pulse gap")
    finally:
        _close_widget(view)


def test_cells_with_fewer_than_200_pairs_are_left_empty_in_grey_with_the_reason_in_the_detail_field(tmp_path):
    """A rare class (about 100 events): its cells are NaN in the values, grey underneath, and the
    detail field says why. Cells with enough pairs are drawn."""
    from lime_apt.app._plot_common import theme_color
    from lime_apt.app.succession_view import MIN_PAIRS
    from lime_apt.core.number_format import format_number

    app, dataset, view = _setup(tmp_path, p_rare=0.005)
    view._min_singles_spin.setValue(50)  # the unranged events (about 100) are a class of their own
    try:
        _start(app, dataset, view)
        result = view._result
        rare = result.class_names.index("unranged")
        counts = result.count.value
        few = counts < MIN_PAIRS
        assert few[rare].all() and few[:, rare].all()  # about 100 events: every cell of their row/column
        assert not few[_cell(view, "Fe", "O")]

        shown = _shown(view)
        grey = view._empty_image.image  # image[x, y, rgba]
        expected = tuple(theme_color("empty_cell")[:3])
        for row in range(len(counts)):
            for column in range(len(counts)):
                if few[row, column]:
                    assert np.isnan(shown[row, column])
                    assert tuple(grey[column, row, :3]) == expected and grey[column, row, 3] == 255
                    tip = view.detail_text(row, column)
                    assert "Left empty" in tip and f"fewer than {MIN_PAIRS}" in tip
                    assert f"{format_number(counts[row, column], 0, grouped=True)} pairs" in tip
                    assert view.detail(row, column)["reason"] and view.detail(row, column)["forward"] is None
                else:
                    assert np.isfinite(shown[row, column])
                    assert grey[column, row, 3] == 0
    finally:
        _close_widget(view)


def test_an_empty_cell_is_grey_at_its_own_row_and_column_not_its_mirror_image(tmp_path):
    """Al -> Fe never happens, Fe -> Al is common: only the cell of row Al and column Fe is empty,
    and its grey sits there (the image takes image[x, y] = image[column, row])."""
    from lime_apt.app.succession_view import MIN_PAIRS

    app, dataset, view = _setup(tmp_path, never_fe_after_al=True)
    try:
        _start(app, dataset, view)
        al_fe, fe_al = _cell(view, "Al", "Fe"), _cell(view, "Fe", "Al")
        counts = view._result.count.value
        assert counts[al_fe] == 0 and counts[fe_al] > 500
        shown = _shown(view)
        assert np.isnan(shown[al_fe]) and np.isfinite(shown[fe_al])
        grey = view._empty_image.image
        assert grey[al_fe[1], al_fe[0], 3] == 255  # image[column, row]
        assert grey[fe_al[1], fe_al[0], 3] == 0
        assert np.count_nonzero(grey[:, :, 3]) == np.count_nonzero(counts < MIN_PAIRS)
        assert "Left empty: only 0 pairs" in view.detail_text(*al_fe)
        # in the direction display the reverse order's few pairs empty the mirror cell as well
        view._direction_check.setChecked(True)
        shown = _shown(view)
        assert np.isnan(shown[al_fe]) and np.isnan(shown[fe_al])
        assert "the reverse order" in view.detail_text(*fe_al)
    finally:
        _close_widget(view)


def test_the_detail_field_gives_both_orders_and_the_direction_difference(tmp_path):
    """The numbers of a cell: pairs, the table of all five quantities with value, control, excess
    +- error and z, the same for the reverse order, and the direction difference +- error with z;
    the quantity chosen is the one marked."""
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        result = view._result
        row, column = _cell(view, "Fe", "O")
        _set_combo(view._quantity_combo, "d_lt2")
        d = view.detail(row, column)
        assert (d["a"], d["b"], d["selected"]) == ("Fe", "O", "d_lt2")
        n_ab, n_ba = result.count.value[row, column], result.count.value[column, row]
        assert d["pairs"] == n_ab and d["reverse_pairs"] == n_ba and d["reason"] is None
        lines = view.detail_text(row, column).split("\n")
        from lime_apt.core.number_format import format_number
        assert lines[0] == f"Fe → O — {format_number(n_ab, 0, grouped=True)} pairs"

        def table_row(label, after=0):
            """The `after`-th line that starts with `label` plus a tab, as its fields."""
            found = [line.split("\t") for line in lines if line.startswith(label + "\t")]
            return found[after]

        # forward table: label, value, control, excess +- error, z
        for key, label, fmt, dfmt in (
            ("gap", "Pulse gap", ".3f", "+.3f"), ("next", "P(next pulse)", ".4f", "+.4f"),
            ("d_lt2", "P(< 2 mm)", ".4f", "+.4f"), ("d_lt5", "P(< 5 mm)", ".4f", "+.4f"),
            ("count", "Count", ".0f", "+.0f"),
        ):
            cell = getattr(result, key)
            fields = table_row(label, 0)
            assert fields[1:] == [
                format(cell.value[row, column], fmt), format(cell.control[row, column], fmt),
                f"{format(cell.excess[row, column], dfmt)} ± {format(cell.err[row, column], fmt)}",
                f"z {cell.z[row, column]:+.1f}",
            ], (label, fields)
            # the reverse order: label, value, excess +- error, z
            reverse = table_row(label, 1)
            assert reverse[1:] == [
                format(cell.value[column, row], fmt),
                f"{format(cell.excess[column, row], dfmt)} ± {format(cell.err[column, row], fmt)}",
                f"z {cell.z[column, row]:+.1f}",
            ], (label, reverse)
        assert f"O → Fe — {format_number(n_ba, 0, grouped=True)} pairs" in lines
        # the direction difference, for the four quantities that have one
        dd = result.direction["d_lt2"]
        assert "Direction difference (Fe → O) − (O → Fe)" in lines
        assert table_row("P(< 2 mm)", 2) == [
            "P(< 2 mm)", f"{dd.diff[row, column]:+.4f} ± {dd.err[row, column]:.4f}", f"z {dd.z[row, column]:+.1f}"]
        assert dd.diff[row, column] > 0.3  # the planted order has the right sign
        assert [line for line in lines if line.startswith("Count\t")].__len__() == 2  # no count in the direction table

        # the other order is the same numbers the other way round, with the opposite sign
        reverse_text = view.detail_text(column, row)
        assert reverse_text.split("\n")[0] == f"O → Fe — {format_number(n_ba, 0, grouped=True)} pairs"
        assert f"{dd.diff[column, row]:+.4f}" in reverse_text and dd.diff[column, row] < 0

        # on the diagonal of the direction display the field says so
        view._direction_check.setChecked(True)
        assert "No direction on the diagonal" in view.detail_text(row, row)
        # the quantity marked follows the choice
        _set_combo(view._quantity_combo, "gap")
        assert view.detail(row, column)["selected"] == "gap"
    finally:
        _close_widget(view)


def test_the_direction_matrix_is_antisymmetric_and_empty_on_the_diagonal(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        n = len(view._result.class_names)
        for quantity in ("gap", "next", "d_lt2", "d_lt5"):
            for show in ("excess", "z"):
                _set_combo(view._quantity_combo, quantity)
                _set_combo(view._show_combo, show)
                view._direction_check.setChecked(True)
                shown = _shown(view)
                assert np.all(np.isnan(np.diag(shown)))
                off = ~np.eye(n, dtype=bool)
                assert np.isfinite(shown[off]).all()
                assert np.allclose(shown[off], -shown.T[off])
                view._direction_check.setChecked(False)
        # and the plain matrix is not antisymmetric (it would then show nothing but the order)
        _set_combo(view._quantity_combo, "d_lt2")
        shown = _shown(view)
        assert not np.allclose(shown, -shown.T, equal_nan=True)
    finally:
        _close_widget(view)


def test_the_direction_toggle_is_off_for_the_count_with_the_reason_and_comes_back(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view._direction_check.setChecked(True)
        _set_combo(view._quantity_combo, "count")
        assert not view._direction_check.isEnabled() and not view._direction_check.isChecked()
        assert "carry no direction" in view._direction_check.toolTip()
        assert "N(A → B) − N(B → A)" in view._direction_check.toolTip()
        n = len(view._result.class_names)
        assert np.isfinite(_shown(view)).sum() >= n * n - 2  # the plain count excess is drawn
        _set_combo(view._quantity_combo, "d_lt2")
        assert view._direction_check.isEnabled() and view._direction_check.isChecked()  # as it was
        assert np.all(np.isnan(np.diag(_shown(view))))  # the direction matrix again
    finally:
        _close_widget(view)


def test_without_a_range_file_the_view_says_so_and_computes_nothing(tmp_path, monkeypatch):
    from lime_apt.app import succession_view
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    app, dataset, view = _setup(tmp_path)
    calls = _count_calls(monkeypatch, succession_view, "successor_matrix")
    try:
        no_ranges = Dataset(name="n", epos=read_epos(tmp_path / "succession.epos"), ranges=None)
        view.set_dataset(no_ranges)
        app.processEvents()
        assert not view._no_ranges_label.isHidden()
        assert "range file" in view._no_ranges_label.text()
        assert view._content.isHidden()
        assert view._running is None and view._worker is None
        assert calls["successor_matrix"] == [] and len(no_ranges.results) == 0
        # and a dataset with ranges afterwards works again
        _start(app, dataset, view)
        assert view._no_ranges_label.isHidden() and not view._content.isHidden()
    finally:
        _close_widget(view)


def test_the_classes_m_8_and_above_are_not_a_row_and_their_pairs_are_counted_above_the_matrix(tmp_path):
    """No row or column for m >= 8; the line above the matrix says how many pairs they cost.
    Built here: single events with a few events of nine ions among them."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.succession_view import SuccessionView
    from lime_apt.core.number_format import format_number
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    app = QApplication.instance() or QApplication([])
    rng = np.random.default_rng(3)
    n_events = 6000
    mult = np.where(rng.random(n_events) < 0.03, 9, 1)
    n_ions = int(mult.sum())
    records = np.zeros(n_ions, dtype=EPOS_DTYPE)
    records["m_n"] = rng.choice([54.5, 15.5, 27.0], n_ions)
    records["det_x"], records["det_y"] = rng.normal(0, 10, n_ions), rng.normal(0, 10, n_ions)
    first = np.r_[0, np.cumsum(mult)[:-1]]
    records["pslep"][first] = rng.geometric(0.05, n_events)
    records["ipp"][first] = mult
    epos_path, rrng_path = tmp_path / "big.epos", tmp_path / "big.rrng"
    records.tofile(epos_path)
    rrng_path.write_text(RRNG)
    dataset = Dataset(name="big", epos=read_epos(epos_path), ranges=read_rrng(rrng_path))
    view = SuccessionView()
    view._min_singles_spin.setValue(100)
    try:
        _start(app, dataset, view)
        big = mult >= 8
        n_excluded = int((big[:-1] | big[1:]).sum())
        assert n_excluded > 0
        assert not any("8" in name for name in view._result.class_names)
        text = view._exclusion_label.text()
        assert f"{format_number(n_excluded, grouped=True)} pairs involve an event of m ≥ 8" in text
        from lime_apt.core.number_format import format_number
        assert format_number(n_events - 1, grouped=True) in text
        assert view._matrix_image.image.shape[:2] == (len(view._result.class_names),) * 2
    finally:
        _close_widget(view)


def test_theme_switch_recolors_without_computing(tmp_path, monkeypatch):
    """The theme sets the diverging colormap and the grey of the empty cells; the data stay."""
    from lime_apt.app import succession_view
    from lime_apt.app._plot_common import LIGHT, default_diverging_colormap, theme_color

    app, dataset, view = _setup(tmp_path, p_rare=0.005)
    view._min_singles_spin.setValue(50)
    calls = _count_calls(monkeypatch, succession_view, "successor_matrix")
    try:
        _start(app, dataset, view)
        dark_values = _shown(view)
        rare = view._result.class_names.index("unranged")
        n_calls = len(calls["successor_matrix"])
        assert tuple(view._empty_image.image[0, rare, :3]) == tuple(theme_color("empty_cell")[:3])
        dark_map = view._color_bar.colorMap()

        def in_light():
            app.processEvents()
            assert tuple(view._empty_image.image[0, rare, :3]) == tuple(theme_color("empty_cell")[:3])
            assert theme_color("empty_cell") != _dark_empty
            assert default_diverging_colormap() == "RdBu_r"
            return view._color_bar.colorMap()

        _dark_empty = theme_color("empty_cell")
        light_map = _with_theme(LIGHT, in_light)
        assert not np.array_equal(light_map.color, dark_map.color)  # berlin -> RdBu_r
        app.processEvents()
        assert tuple(view._empty_image.image[0, rare, :3]) == tuple(_dark_empty[:3])  # DARK again
        assert np.allclose(_shown(view), dark_values, equal_nan=True)
        assert len(calls["successor_matrix"]) == n_calls and view._running is None
    finally:
        _close_widget(view)


def test_the_explanation_names_the_limits_of_what_the_matrix_says(tmp_path):
    from lime_apt.app import succession_view
    from lime_apt.app._explanation_common import CollapsibleExplanation

    _app, _dataset, view = _setup(tmp_path)
    try:
        assert isinstance(view._explanation_label, CollapsibleExplanation)
        assert view._explanation_label.has_details()
        details = succession_view._EXPLANATION_DETAILS
        assert "Counts show none" in details  # no direction from counts
        assert "baseline" in details and "not against zero" in details  # closeness only against it
        assert "not an energy" in details  # the pulse gap
        assert "the detector, not the lattice site" in details  # "same place"
    finally:
        _close_widget(view)

def test_the_succession_tab_comes_directly_after_co_evaporation(tmp_path):
    """The tab is built with the dataset's other views, right after "Co-evaporation"."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.main_window import MainWindow
    from lime_apt.app.succession_view import SuccessionView
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    app = QApplication.instance() or QApplication([])
    epos_path, rrng_path = tmp_path / "t.epos", tmp_path / "t.rrng"
    _write_epos(epos_path, n_events=3000)
    rrng_path.write_text(RRNG)
    window = MainWindow()
    try:
        window._on_dataset_loaded(Dataset(name="t", epos=read_epos(epos_path), ranges=read_rrng(rrng_path)))
        tabs = window._view_area.widget(0)
        titles = [tabs.tabText(i) for i in range(tabs.count())]
        assert titles.index("Succession") == titles.index("Co-evaporation") + 1
        assert isinstance(tabs.widget(titles.index("Succession")), SuccessionView)
        view = tabs.widget(titles.index("Succession"))
        _wait_until_idle(app, view)
    finally:
        _close_widget(window)


def test_the_color_bar_label_names_the_quantity_in_full(tmp_path):
    """pyqtgraph axis labels are HTML: a "<" in "P(< 2 mm)" opened a tag and cut the label to "P(".
    Found on the screenshots of the acceptance."""
    _app, dataset, view = _setup(tmp_path)
    try:
        _start(_app, dataset, view)
        axis = view._color_bar.getAxis("left")
        _set_combo(view._quantity_combo, "d_lt2")
        assert axis.label.toPlainText().strip() == "P(< 2 mm): excess"
        _set_combo(view._quantity_combo, "d_lt5")
        _set_combo(view._show_combo, "z")
        assert axis.label.toPlainText().strip() == "P(< 5 mm): z"
        view._direction_check.setChecked(True)
        assert axis.label.toPlainText().strip() == "P(< 5 mm): (A → B) − (B → A) [z]"
        _set_combo(view._quantity_combo, "gap")
        _set_combo(view._show_combo, "excess")
        assert axis.label.toPlainText().strip() == "Pulse gap: (A → B) − (B → A)"
    finally:
        _close_widget(view)


# --- Grid and cell values ---------------------------------------------------------------------


def _luminance(rgb):
    """Relative luminance of an sRGB color (0-255), WCAG 2."""
    channels = []
    for c in rgb[:3]:
        c = c / 255.0
        channels.append(c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _contrast(a, b):
    """WCAG contrast ratio of two colors (1 = none, 21 = black on white)."""
    la, lb = _luminance(a), _luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def _big(view, app, width=1100, height=850):
    """Size the view generously and let its layout settle (cell texts depend on the pixels)."""
    view.resize(width, height)
    _settle_layout(view._matrix_plot, view._color_bar)


def _cell_texts(view):
    """{(row, column): TextItem} of the values written in the cells."""
    return {(row, column): item for item, _value, row, column in view._cell_texts}


def test_the_value_is_written_in_each_cell_with_the_detail_fields_rounding(tmp_path):
    """With 3 classes the cells are large: every non-empty cell shows its displayed value, rounded
    as in the detail field (z with one decimal), in the right row and column."""
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        _big(view, app)
        result = view._result
        n = len(result.class_names)
        _set_combo(view._quantity_combo, "d_lt2")
        texts = _cell_texts(view)
        assert set(texts) == {(r, c) for r in range(n) for c in range(n)}
        for (row, column), item in texts.items():
            assert item.toPlainText() == f"{result.d_lt2.excess[row, column]:+.4f}"
            assert item.isVisible()
            assert (item.pos().x(), item.pos().y()) == (column, row)  # x is the successor
            assert item.toPlainText() in view.detail_text(row, column)  # the detail field's rounding

        _set_combo(view._show_combo, "z")
        texts = _cell_texts(view)
        for (row, column), item in texts.items():
            assert item.toPlainText() == f"{result.d_lt2.z[row, column]:+.1f}"
            assert f"z {item.toPlainText()}" in view.detail_text(row, column)
        view._direction_check.setChecked(True)
        texts = _cell_texts(view)  # the diagonal has no direction: no text
        assert set(texts) == {(r, c) for r in range(n) for c in range(n) if r != c}
        for (row, column), item in texts.items():
            assert item.toPlainText() == f"{result.direction['d_lt2'].z[row, column]:+.1f}"
        _set_combo(view._show_combo, "excess")
        for (row, column), item in _cell_texts(view).items():
            assert item.toPlainText() == f"{result.direction['d_lt2'].diff[row, column]:+.4f}"
        view._direction_check.setChecked(False)
        _set_combo(view._quantity_combo, "count")
        for (row, column), item in _cell_texts(view).items():
            assert item.toPlainText() == f"{result.count.excess[row, column]:+.0f}"
    finally:
        _close_widget(view)


def test_cells_left_empty_carry_no_text(tmp_path):
    app, dataset, view = _setup(tmp_path, p_rare=0.005)
    view._min_singles_spin.setValue(50)
    try:
        _start(app, dataset, view)
        _big(view, app)
        few = view._result.count.value < 200
        assert few.any()
        texts = _cell_texts(view)
        assert set(texts) == {(r, c) for r in range(few.shape[0]) for c in range(few.shape[1]) if not few[r, c]}
    finally:
        _close_widget(view)


def test_the_text_is_dropped_when_the_cells_are_too_small_not_shrunk(tmp_path):
    """Small cells: no text at all (it would have to be smaller than readable); the font is the
    same size at every window size; back to a large window the text is there again."""
    app, dataset, view = _setup(tmp_path, p_rare=0.005)
    view._min_singles_spin.setValue(50)
    try:
        _start(app, dataset, view)
        _big(view, app)
        items = list(_cell_texts(view).values())
        assert items and all(item.isVisible() for item in items)
        size = items[0].textItem.font().pointSizeF()
        view.resize(330, 260)
        _settle_layout(view._matrix_plot, view._color_bar)
        assert not any(item.isVisible() for item in items)
        assert all(item.textItem.font().pointSizeF() == size for item in items)
        _big(view, app)
        assert all(item.isVisible() for item in items)
    finally:
        _close_widget(view)


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_the_text_contrasts_with_the_color_of_its_cell(tmp_path, theme):
    """Each cell's text is black or white, whichever contrasts more with the color the scale gives
    that cell: at least 4.5 : 1 (WCAG AA for normal text), cell by cell, also after the color
    limits are changed and in the other theme."""
    from lime_apt.app._plot_common import LIGHT

    app, dataset, view = _setup(tmp_path)

    def check():
        view._color_levels.half_width_spin.setValue(0.0)
        _big(view, app)
        cmap = view._color_bar.colorMap()
        lo, hi = view._color_bar.levels()
        assert _cell_texts(view)
        for (row, column), item in _cell_texts(view).items():
            value = float(item.toPlainText())
            t = float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))
            cell_color = cmap.map(t, mode="byte")
            text_color = item.textItem.defaultTextColor().getRgb()
            assert _contrast(text_color, cell_color) >= 4.5, (row, column, text_color, cell_color)
        # a user-set limit recolors the text
        view._color_levels.half_width_spin.setValue(0.02)
        lo, hi = view._color_bar.levels()
        for item in _cell_texts(view).values():
            value = float(item.toPlainText())
            cell_color = cmap.map(float(np.clip((value - lo) / (hi - lo), 0.0, 1.0)), mode="byte")
            assert _contrast(item.textItem.defaultTextColor().getRgb(), cell_color) >= 4.5

    try:
        _start(app, dataset, view)
        _set_combo(view._quantity_combo, "d_lt2")
        if theme == "light":
            _with_theme(LIGHT, check)
        else:
            check()
    finally:
        _close_widget(view)


def test_both_kinds_of_text_color_occur(tmp_path):
    """Not a constant color: a strongly colored cell and a pale one get different text colors."""
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        _big(view, app)
        colors = {item.textItem.defaultTextColor().getRgb()[:3] for item in _cell_texts(view).values()}
        assert len(colors) == 2
    finally:
        _close_widget(view)


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_the_grid_and_frame_stand_out_from_the_middle_color_of_the_scale(tmp_path, theme):
    """Thin lines between the cells and a frame, in the theme's grid color, which contrasts with the
    scale's center color (the color of a cell near the baseline) by at least 3 : 1 in both themes."""
    from lime_apt.app._plot_common import LIGHT, theme_color

    app, dataset, view = _setup(tmp_path)

    def check():
        n = len(view._result.class_names)
        center = view._color_bar.colorMap().map(0.5, mode="byte")
        grid = tuple(theme_color("matrix_grid")[:3])
        assert _contrast(grid, center) >= 3.0, (theme, grid, center)
        # the lines are drawn in that color
        assert view._grid_item.opts["pen"].color().getRgb()[:3] == grid
        assert view._frame_item.opts["pen"].color().getRgb()[:3] == grid
        # n + 1 lines each way between the cells (n - 1 inner, 2 outer), the frame is the four outer ones
        x, y = view._grid_item.getData()
        assert x.size == 2 * 2 * (n + 1) and y.size == x.size
        assert set(np.round(x, 3)) | set(np.round(y, 3)) == {-0.5 + k for k in range(n + 1)}
        fx, fy = view._frame_item.getData()
        assert fx.size == 5 and (min(fx), max(fx), min(fy), max(fy)) == (-0.5, n - 0.5, -0.5, n - 0.5)
        assert view._frame_item.opts["pen"].widthF() > view._grid_item.opts["pen"].widthF()

    try:
        _start(app, dataset, view)
        if theme == "light":
            _with_theme(LIGHT, check)
        else:
            check()
    finally:
        _close_widget(view)


def test_the_show_entries_say_difference_in_the_direction_display_and_the_choice_stays(tmp_path):
    """With the direction difference on, what is shown is not an excess over a control: the entries
    read "Difference" and "z (difference / error)". The choice (index) is kept when the toggle goes
    on and off, in either state, and for the count (no direction display) the entries are the
    plain ones."""
    app, dataset, view = _setup(tmp_path)
    combo = view._show_combo
    plain = ["Excess over control", "z (excess / error)"]
    direction = ["Difference", "z (difference / error)"]
    try:
        _start(app, dataset, view)
        assert [combo.itemText(i) for i in range(2)] == plain

        view._direction_check.setChecked(True)
        assert [combo.itemText(i) for i in range(2)] == direction
        assert combo.currentText() == "Difference" and combo.currentData() == "excess"
        view._direction_check.setChecked(False)
        assert [combo.itemText(i) for i in range(2)] == plain and combo.currentText() == "Excess over control"

        _set_combo(combo, "z")
        view._direction_check.setChecked(True)
        assert combo.currentText() == "z (difference / error)" and combo.currentData() == "z"
        view._direction_check.setChecked(False)
        assert combo.currentText() == "z (excess / error)" and combo.currentData() == "z"

        view._direction_check.setChecked(True)  # the count has no direction display: plain entries again
        _set_combo(view._quantity_combo, "count")
        assert [combo.itemText(i) for i in range(2)] == plain and combo.currentData() == "z"
        _set_combo(view._quantity_combo, "d_lt2")  # and back to the direction display
        assert [combo.itemText(i) for i in range(2)] == direction and combo.currentData() == "z"
        assert "Difference" in combo.toolTip() and "Excess" in combo.toolTip()
    finally:
        _close_widget(view)


# --- The square drawing area --------------------------------------------------------------------


def _settle_square(view, app, timeout=20.0):
    """Process events until the plot's geometry has stopped changing (it squares itself in a
    chain of passes of its own timer)."""
    _settle_layout(view._matrix_plot, view._color_bar, timeout=timeout)


@pytest.mark.parametrize(("width", "height"), [(1500, 700), (1000, 900), (560, 1150), (900, 500)])
def test_the_view_box_is_square_in_wide_and_tall_windows_and_the_matrix_fills_it(tmp_path, width, height):
    """The matrix is drawn in a square drawing area: no black bands left and right of it. Wide, tall
    and in-between windows: the ViewBox is square (to a pixel), the plot stays inside the window, the
    color bar sits directly right of the matrix, and the matrix covers the ViewBox's whole view."""
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view.resize(width, height)
        _settle_square(view, app)
        plot = view._matrix_plot
        vb = plot.getViewBox()
        box = vb.geometry()
        assert abs(box.width() - box.height()) <= 2, (width, height, box)
        assert box.width() > 100
        # inside the window: nothing is cut off at the right
        right_edge = plot.mapTo(view, plot.rect().topRight()).x()
        assert right_edge <= view.width() + 1, (right_edge, view.width())
        # the color bar directly right of the matrix: its left edge is within a few pixels of the
        # ViewBox's right edge (the bar's own margin), not at the other end of a wide window
        bar_left = view._color_bar.sceneBoundingRect().left()
        assert 0 <= bar_left - vb.sceneBoundingRect().right() < 60
        # the matrix fills the view: the view range is the matrix's box, give or take its frame
        n = len(view._result.class_names)
        (x0, x1), (y0, y1) = vb.viewRange()
        assert (x1 - x0) == pytest.approx(n, rel=0.06) and (y1 - y0) == pytest.approx(n, rel=0.06)
        assert x0 <= -0.5 and x1 >= n - 0.5 and y0 <= -0.5 and y1 >= n - 0.5
        rect = view._matrix_image.sceneBoundingRect()
        covered = rect.intersected(vb.sceneBoundingRect())
        assert covered.width() * covered.height() >= 0.93 * vb.sceneBoundingRect().width() * vb.sceneBoundingRect().height()
    finally:
        _close_widget(view)


def test_the_matrix_plot_is_the_shared_square_plot_widget_with_its_own_timer(tmp_path):
    """The building block of the Saxey plot (issue #42: its follow-up check runs on a timer the
    widget owns, no `QTimer.singleShot` with a bound method)."""
    from PySide6.QtCore import QTimer

    from lime_apt.app._plot_common import SquarePlotWidget

    _app, _dataset, view = _setup(tmp_path)
    try:
        assert type(view._matrix_plot) is SquarePlotWidget
        timer = view._matrix_plot._square_timer
        assert isinstance(timer, QTimer) and timer.parent() is view._matrix_plot and timer.isSingleShot()
    finally:
        _close_widget(view)


def test_values_and_grid_still_sit_in_their_cells_after_resizing(tmp_path):
    """The texts and grid are in data coordinates; after the window changes shape they are still at
    the cell centers and the grid still has its lines at the cell edges."""
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        n = len(view._result.class_names)
        for size in ((1400, 800), (600, 1100), (1000, 650)):
            view.resize(*size)
            _settle_square(view, app)
            texts = _cell_texts(view)
            assert set(texts) == {(r, c) for r in range(n) for c in range(n)}
            vb = view._matrix_plot.getViewBox()
            for (row, column), item in texts.items():
                assert (item.pos().x(), item.pos().y()) == (column, row)
                assert vb.viewRect().contains(item.pos())
            x, y = view._grid_item.getData()
            assert set(np.round(x, 3)) | set(np.round(y, 3)) == {-0.5 + k for k in range(n + 1)}
    finally:
        _close_widget(view)


# --- The detail field (instead of a tooltip) ------------------------------------------------------


def _pixel(view, row, column):
    """The widget pixel (of the plot) of the center of cell (row, column)."""
    from PySide6.QtCore import QPointF

    plot = view._matrix_plot
    return plot.mapFromScene(plot.getViewBox().mapViewToScene(QPointF(column, row)))


def _send_mouse(view, kind, pos, button=None, buttons=None):
    """Deliver a mouse event of `kind` to the plot's viewport, synchronously. Not QTest.mouseMove /
    mouseClick: those go through the window system and depend on where the real cursor is (a hover
    test passed on one checkout and failed on another)."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    viewport = view._matrix_plot.viewport()
    none = Qt.MouseButton.NoButton
    local = QPointF(pos)
    event = QMouseEvent(kind, local, QPointF(viewport.mapToGlobal(pos)), button or none, buttons or none,
                        Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(viewport, event)


def _move_to(view, pos):
    from PySide6.QtCore import QEvent

    _send_mouse(view, QEvent.Type.MouseMove, pos)


def _press_release(view, pos):
    """A left click at `pos` of the plot: move there, press, release."""
    from PySide6.QtCore import QEvent, Qt

    left = Qt.MouseButton.LeftButton
    _move_to(view, pos)
    _send_mouse(view, QEvent.Type.MouseButtonPress, pos, left, left)
    _send_mouse(view, QEvent.Type.MouseButtonRelease, pos, left, Qt.MouseButton.NoButton)


def _hover(view, app, row, column):
    _move_to(view, _pixel(view, row, column))
    app.processEvents()


def _click(view, app, row, column):
    _press_release(view, _pixel(view, row, column))
    app.processEvents()


def _title_html(a, b):
    """How the detail field's text starts for the cell a -> b (the heading)."""
    from lime_apt.app.succession_view import detail_title_html

    return detail_title_html(a, b)


def _marker_box(view):
    """(x0, x1, y0, y1) of the marker around the held cell, or None while none is shown."""
    if not view._marker_inner.isVisible():
        return None
    x, y = view._marker_inner.getData()
    return float(min(x)), float(max(x)), float(min(y)), float(max(y))


def test_without_the_mouse_and_a_held_cell_the_field_shows_a_hint(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        view.show()
        assert "cell" in view._detail_label.text() and "click" in view._detail_label.text().lower()
        _start(app, dataset, view)
        hint = view._detail_label.text()
        assert "Move the mouse over a cell" in hint and "click" in hint.lower()
        assert view._pinned is None and _marker_box(view) is None
    finally:
        _close_widget(view)


def test_the_cell_under_the_mouse_is_shown_in_the_detail_field_and_the_hint_returns_when_it_leaves(tmp_path):
    from PySide6.QtCore import QPointF

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        _big(view, app)
        row, column = _cell(view, "Fe", "O")
        hint = view._detail_label.text()
        _hover(view, app, row, column)
        text = view._detail_label.text()
        assert text != hint and text.startswith(_title_html("Fe", "O")) and view._detail_cell == (row, column)
        assert view._hover_cell == (row, column)
        # another cell
        _hover(view, app, column, row)
        assert view._detail_cell == (column, row) and view._detail_label.text().startswith(_title_html("O", "Fe"))
        # the mouse over the axes (outside the cells): the hint
        view._on_mouse_moved(view._matrix_plot.getViewBox().mapViewToScene(QPointF(-3, -3)))
        assert view._detail_label.text() == hint and view._hover_cell is None
        # and leaving the plot
        _hover(view, app, row, column)
        _send_leave(view._matrix_plot.viewport())
        assert view._detail_label.text() == hint
    finally:
        _close_widget(view)


def _send_leave(widget):
    """Send the widget a leave event, as the mouse moving out of it does."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    QApplication.sendEvent(widget, QEvent(QEvent.Type.Leave))
    QApplication.processEvents()


def test_a_click_holds_a_cell_and_a_click_on_it_or_beside_the_matrix_releases_it(tmp_path):
    from PySide6.QtCore import QPoint

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        _big(view, app)
        row, column = _cell(view, "Fe", "O")
        hint = view._detail_label.text()
        _click(view, app, row, column)
        assert view._pinned == ("Fe", "O")
        assert _marker_box(view) is not None and view._detail_cell == (row, column)
        # the mouse over another cell does not change a held cell
        _hover(view, app, column, row)
        assert view._detail_cell == (row, column) and view._pinned == ("Fe", "O")
        # and leaving the plot neither
        _send_leave(view._matrix_plot.viewport())
        assert view._detail_cell == (row, column)
        # another click holds that cell instead
        _click(view, app, column, row)
        assert view._pinned == ("O", "Fe") and view._detail_cell == (column, row)
        # a click on the held cell releases it; the field then follows the mouse (which is over it)
        _click(view, app, column, row)
        assert view._pinned is None and _marker_box(view) is None
        # hold again, and release by a click beside the matrix (on the axis area of the plot)
        _click(view, app, row, column)
        assert view._pinned == ("Fe", "O")
        plot = view._matrix_plot
        outside = plot.mapFromScene(plot.getViewBox().sceneBoundingRect().bottomLeft()) + QPoint(-30, 25)  # the axis area
        _press_release(view, outside)
        app.processEvents()
        assert view._pinned is None and _marker_box(view) is None
        assert view._detail_label.text() == hint
    finally:
        _close_widget(view)


def test_a_click_on_the_color_bar_does_not_release_the_held_cell(tmp_path):
    from PySide6.QtCore import QPointF

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        _big(view, app)
        row, column = _cell(view, "Fe", "O")
        _click(view, app, row, column)
        assert view._pinned == ("Fe", "O")
        plot = view._matrix_plot
        lo, hi = view._color_bar.levels()
        pos = plot.mapFromScene(view._color_bar.getViewBox().mapViewToScene(QPointF(0.5, (lo + hi) / 2 + (hi - lo) * 0.2)))
        _press_release(view, pos)
        app.processEvents()
        assert view._pinned == ("Fe", "O")
    finally:
        _close_widget(view)


def test_the_marker_is_at_the_held_cells_row_and_column_not_the_mirror_cell(tmp_path):
    """Checked with the planted pair: Fe -> O is in row Fe and column O. The marker is the box of that
    cell (x = column, y = row); the field names the pair and its numbers are the planted excess."""
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        _big(view, app)
        row, column = _cell(view, "Fe", "O")
        assert row != column
        _click(view, app, row, column)
        x0, x1, y0, y1 = _marker_box(view)
        assert (round((x0 + x1) / 2, 6), round((y0 + y1) / 2, 6)) == (column, row)
        assert 0.9 < x1 - x0 < 1.0 and 0.9 < y1 - y0 < 1.0
        # not the mirror cell
        assert (round((x0 + x1) / 2, 6), round((y0 + y1) / 2, 6)) != (row, column)
        assert f"{view._result.d_lt2.excess[row, column]:+.4f}" in view._detail_label.text()
        assert view._result.d_lt2.excess[row, column] > 0.3
        # the marker is a double line (dark under light), visible on any cell color
        assert view._marker_outer.opts["pen"].widthF() > view._marker_inner.opts["pen"].widthF()
        # it survives a new result (here: the same class names under another setting)
        view._min_singles_spin.setValue(4000)
        _wait_until_idle(app, view)
        assert view._pinned == ("Fe", "O")
        assert _marker_box(view) is not None
    finally:
        _close_widget(view)


def test_the_marker_goes_when_the_held_cell_is_no_longer_in_the_matrix(tmp_path):
    from lime_apt.io.rrng import read_rrng

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        _big(view, app)
        _click(view, app, *_cell(view, "Fe", "O"))
        assert view._pinned == ("Fe", "O")
        other = tmp_path / "other.rrng"
        other.write_text(RRNG_OTHER.replace("Fe", "Ni"))  # no Fe class any more
        dataset.ranges = read_rrng(other)
        view._recompute()
        _wait_until_idle(app, view)
        assert view._pinned is None and _marker_box(view) is None
        _send_leave(view._matrix_plot.viewport())  # the mouse is still over the matrix: it leaves
        assert "Move the mouse over a cell" in view._detail_label.text()
    finally:
        _close_widget(view)


def test_a_grey_cell_names_the_reason_in_the_field(tmp_path):
    app, dataset, view = _setup(tmp_path, never_fe_after_al=True)
    try:
        _start(app, dataset, view)
        _big(view, app)
        al_fe = _cell(view, "Al", "Fe")
        _click(view, app, *al_fe)
        text = view._detail_label.text()
        assert text.startswith(_title_html("Al", "Fe")) and "Left empty: only 0 pairs" in text
        assert view._pinned == ("Al", "Fe")
        # in the direction display the mirror cell is grey for the same reason, said as such
        fe_al = _cell(view, "Fe", "Al")
        view._direction_check.setChecked(True)
        _click(view, app, *fe_al)
        assert "the reverse order" in view._detail_label.text()
    finally:
        _close_widget(view)


def test_a_change_of_the_quantity_moves_the_highlight_without_a_computation(tmp_path, monkeypatch):
    from lime_apt.app import succession_view

    app, dataset, view = _setup(tmp_path)
    calls = _count_calls(monkeypatch, succession_view, "successor_matrix")
    try:
        _start(app, dataset, view)
        _big(view, app)
        requests = []
        request = view._request
        view._request = lambda key, make_worker: (requests.append(key), request(key, make_worker))
        row, column = _cell(view, "Fe", "O")
        _click(view, app, row, column)

        def highlighted(html):
            """The labels of the table rows that carry the highlight (bgcolor)."""
            import re

            return re.findall(r"<tr bgcolor=[^>]*><td[^>]*>(?:<b>)?([^<]*(?:&lt;[^<]*)?)", html)

        _set_combo(view._quantity_combo, "d_lt2")
        first = highlighted(view._detail_label.text())
        assert first and all(label.replace("&lt;", "<").startswith("P(< 2 mm)") for label in first), first
        _set_combo(view._quantity_combo, "gap")
        second = highlighted(view._detail_label.text())
        assert second and all(label.startswith("Pulse gap") for label in second), second
        _set_combo(view._quantity_combo, "count")  # the count has no direction row: only the tables
        third = highlighted(view._detail_label.text())
        assert third and all(label.startswith("Count") for label in third), third
        assert requests == [] and len(calls["successor_matrix"]) == 1 and view._running is None
    finally:
        _close_widget(view)


def test_the_theme_change_redraws_the_field_and_keeps_the_held_cell(tmp_path):
    from lime_apt.app._plot_common import LIGHT

    app, dataset, view = _setup(tmp_path)

    def in_light():
        app.processEvents()
        return view._detail_label.text(), view._pinned, _marker_box(view)

    try:
        _start(app, dataset, view)
        _big(view, app)
        row, column = _cell(view, "Fe", "O")
        _click(view, app, row, column)
        dark_html, dark_pinned, dark_box = view._detail_label.text(), view._pinned, _marker_box(view)
        light_html, light_pinned, light_box = _with_theme(LIGHT, in_light)
        assert light_pinned == dark_pinned == ("Fe", "O") and light_box == dark_box
        assert "Fe → O" in light_html
        assert light_html != dark_html  # the highlight color is the theme's
        app.processEvents()
        assert view._detail_label.text() == dark_html  # and back
    finally:
        _close_widget(view)


def test_the_field_has_a_constant_size_and_the_matrix_does_not_move_when_its_content_changes(tmp_path):
    """Hint, a cell with all its sections, a grey cell, the direction display, the count: the field is
    the same size every time, and the plot's geometry does not change."""
    app, dataset, view = _setup(tmp_path, never_fe_after_al=True)
    try:
        _start(app, dataset, view)
        _big(view, app)
        panel = view._detail_panel
        size = panel.size()
        plot_geometry = view._matrix_plot.geometry()
        assert size.width() > 250 and size.height() > 150
        assert panel.minimumSize() == panel.maximumSize() == size  # fixed, not just left as it was
        fe_o, al_fe = _cell(view, "Fe", "O"), _cell(view, "Al", "Fe")
        for action in (
            lambda: _hover(view, app, *fe_o),
            lambda: _click(view, app, *fe_o),
            lambda: _hover(view, app, *al_fe),
            lambda: _set_combo(view._quantity_combo, "count"),
            lambda: _set_combo(view._quantity_combo, "gap"),
            lambda: view._direction_check.setChecked(True),
            lambda: _click(view, app, *al_fe),
            lambda: _set_combo(view._show_combo, "z"),
            lambda: view._direction_check.setChecked(False),
        ):
            action()
            for _ in range(10):
                app.processEvents()
            assert panel.size() == size, view._detail_label.text()[:80]
            assert view._matrix_plot.geometry() == plot_geometry
            # whatever it shows fits: the text needs no more height than the label has
            assert view._detail_label.heightForWidth(view._detail_label.width()) <= view._detail_label.height() + 1
        # the content never needs more room than the field has
        assert view._detail_label.sizeHint().height() <= panel.height()
    finally:
        _close_widget(view)


def test_the_field_sits_right_of_the_matrix_and_moves_below_it_in_a_narrow_window(tmp_path):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view.resize(1500, 800)
        _settle_square(view, app)
        plot, panel = view._matrix_plot, view._detail_panel
        plot_box = plot.mapTo(view, plot.rect().topLeft()), plot.mapTo(view, plot.rect().bottomRight())
        panel_top_left = panel.mapTo(view, panel.rect().topLeft())
        assert panel_top_left.x() >= plot_box[1].x() - 2  # right of the plot (and its color bar)
        assert panel_top_left.x() - plot_box[1].x() < 80  # directly beside it
        assert panel.mapTo(view, panel.rect().bottomRight()).x() <= view.width() + 1
        assert panel_top_left.y() < plot_box[1].y()  # at the height of the plot, not under it

        view.resize(560, 1200)
        _settle_square(view, app)
        plot_box = plot.mapTo(view, plot.rect().topLeft()), plot.mapTo(view, plot.rect().bottomRight())
        panel_top_left = panel.mapTo(view, panel.rect().topLeft())
        assert panel_top_left.y() >= plot_box[1].y() - 2  # below the plot
        assert panel.size().width() == view._detail_panel.width()
        assert panel.mapTo(view, panel.rect().bottomRight()).x() <= view.width() + 1
        assert plot.mapTo(view, plot.rect().bottomRight()).x() <= view.width() + 1
    finally:
        _close_widget(view)


def test_the_plot_has_no_auto_range_button(tmp_path):
    """pyqtgraph's "A" button appeared at the plot's lower left while the mouse was over it (seen on the
    screenshots); the view is fixed to the matrix, so there is nothing for it to do."""
    _app, _dataset, view = _setup(tmp_path)
    try:
        item = view._matrix_plot.getPlotItem()
        assert item.buttonsHidden and not item.autoBtn.isVisible()
    finally:
        _close_widget(view)


def test_there_is_no_tooltip_on_the_matrix_any_more(tmp_path):
    from lime_apt.app import succession_view

    _app, _dataset, view = _setup(tmp_path)
    try:
        assert not hasattr(view, "cell_tooltip") and not hasattr(succession_view, "QToolTip")
        assert view._matrix_plot.toolTip() == "" and view._matrix_plot.viewport().toolTip() == ""
    finally:
        _close_widget(view)


def test_the_plot_settles_with_the_explanation_open_and_in_the_light_theme(tmp_path):
    """With the explanation card open (its state is shared by all views, and an earlier test of a full
    run may have left it open) the plot's geometry never settled: the height the area gave the plot
    came from a chrome measured between a resize and the layout pass, which was wrong by the size
    change, and the plot's size cycled. Found as a failure of the contrast test in every full run;
    alone it passed. The settle helper fails after 30 s; the sizes must also be square when it ends."""
    from lime_apt.app._plot_common import LIGHT

    app, dataset, view = _setup(tmp_path)

    def check():
        for size in ((1100, 850), (1100, 850), (760, 900), (1400, 700)):
            view._color_levels.half_width_spin.setValue(0.0)
            view.resize(*size)
            _settle_square(view, app, timeout=10.0)
            box = view._matrix_plot.getViewBox().geometry()
            assert abs(box.width() - box.height()) <= 2, (size, box)

    try:
        _start(app, dataset, view)
        view._explanation_label._on_header_clicked()  # open
        app.processEvents()
        assert view._explanation_label.is_expanded()
        check()
        _with_theme(LIGHT, check)
    finally:
        if view._explanation_label.is_expanded():
            view._explanation_label._on_header_clicked()  # the state is shared: close it again
        _close_widget(view)


@pytest.mark.parametrize("width", [1100, 800, 560])
def test_the_matrix_does_not_move_when_the_baseline_line_changes_its_text(tmp_path, width):
    """The baseline line ("Baseline of successive events, ...") is longer in some displays than in
    others -- the z and direction variants add a sentence -- and wraps onto a second line at a
    width where the shorter one fits on one. The label keeps the height of its longest variant
    for every quantity and display at the current width, so the matrix does not jump (8 px when the
    direction difference was switched off in "z" display, seen on Linux at 1100 px); the same at a
    window narrower than the 1100 px of the first test, where more of the variants wrap."""
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        _big(view, app, width, 850)
        label = view._baseline_label
        seen = set()
        # Not "next": its longer name lets the row of controls above wrap onto another line, which
        # moves everything below it and has nothing to do with the baseline line.
        for quantity in ("gap", "d_lt2", "count"):
            _set_combo(view._quantity_combo, quantity)
            for show in ("excess", "z"):
                _set_combo(view._show_combo, show)
                for direction in (True, False):
                    view._direction_check.setChecked(direction)
                    for _ in range(10):
                        app.processEvents()
                    plot = view._matrix_plot
                    seen.add((plot.mapTo(view, plot.rect().topLeft()).toTuple(), plot.size().toTuple(), label.height()))
                    assert label.heightForWidth(label.width()) <= label.height() + 1, label.text()
        assert len(seen) == 1, seen
    finally:
        _close_widget(view)


@pytest.mark.parametrize("width", [800, 560])
def test_the_matrix_does_not_move_when_the_row_of_controls_changes_its_text(tmp_path, width):
    """Switching the quantity or the display changes texts in the row of controls above the matrix
    (the "Show" entries, the quantity, the color fields' unit) and so where it wraps: "P(next pulse)"
    with "Show: Difference" wrapped onto one more line and the matrix jumped by ~32 px (issue #74).
    The row keeps the height of its tallest variant at the current width, as the baseline line does."""
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        _big(view, app, width, 850)
        seen = {}
        for quantity in ("gap", "next", "d_lt2", "d_lt5", "count"):
            _set_combo(view._quantity_combo, quantity)
            for show in ("excess", "z"):
                _set_combo(view._show_combo, show)
                for direction in (False, True):
                    view._direction_check.setChecked(direction)
                    _settle_layout(view._matrix_plot, view._color_bar)
                    plot = view._matrix_plot
                    seen[(quantity, show, direction)] = plot.mapTo(view, plot.rect().topLeft()).y()
        assert max(seen.values()) - min(seen.values()) <= 1, seen
    finally:
        _close_widget(view)


def test_unranged_and_ambiguous_ions_are_two_classes_in_the_view_and_in_its_csv_export(tmp_path):
    """Issue #85: ions outside every range and ions in overlapping ranges are separate classes,
    in the result, on the matrix' axes and in the exported data."""
    from lime_apt.app._plot_data import export_data
    from lime_apt.app._plot_export import exportable_plots

    app, dataset, view = _setup(tmp_path, rrng=RRNG_OVERLAP, p_rare=0.1, p_ambiguous=0.1)
    try:
        _start(app, dataset, view)
        names = view._result.class_names
        assert names[-2:] == ["unranged", "ambiguous"] and names.count("unranged") == 1
        entry = exportable_plots(view)[0]
        text = export_data(entry, tmp_path / "matrix.csv").read_text(encoding="utf-8")
        body = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
        assert "unranged" in body and "ambiguous" in body
    finally:
        _close_widget(view)


def _write_few_singles(path, n_singles: int, n_pairs: int = 3000, seed: int = 0) -> None:
    """Events of two ions (Fe and O, positions and gaps random) and `n_singles` single events of Fe
    among them."""
    rng = np.random.default_rng(seed)
    singles = set(rng.choice(n_pairs, size=n_singles, replace=False).tolist()) if n_singles else set()
    rows = []
    for k in range(n_pairs):
        if k in singles:
            rows.append((SPECIES_MASS["Fe"], int(rng.geometric(0.02)), 1))
        rows.append((SPECIES_MASS["Fe"], int(rng.geometric(0.02)), 2))
        rows.append((SPECIES_MASS["O"], 0, 0))
    records = np.zeros(len(rows), dtype=EPOS_DTYPE)
    records["m_n"] = [r[0] for r in rows]
    records["pslep"] = [r[1] for r in rows]
    records["ipp"] = [r[2] for r in rows]
    records["det_x"] = rng.uniform(-30, 30, len(rows))
    records["det_y"] = rng.uniform(-30, 30, len(rows))
    records.tofile(path)


@pytest.mark.parametrize("n_singles", [0, 1, 2])
def test_a_dataset_with_no_or_very_few_single_events_shows_an_empty_matrix_with_a_hint(tmp_path, n_singles):
    """Issue #153: with very few single events (or none) "Cannot set range [nan, nan]" was raised.
    The view shows the matrix with every cell empty and a short hint, raises nothing and logs nothing, also with
    "Min. single events" at 1 (each species with a single event a class)."""
    import logging
    import sys

    from PySide6.QtCore import qInstallMessageHandler
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.succession_view import SuccessionView
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    app = QApplication.instance() or QApplication([])
    _write_few_singles(tmp_path / "few.epos", n_singles)
    (tmp_path / "few.rrng").write_text(RRNG)
    dataset = Dataset(name="few.epos", epos=read_epos(tmp_path / "few.epos"), ranges=read_rrng(tmp_path / "few.rrng"))

    reports: list[str] = []

    class _Recorder(logging.Handler):
        def emit(self, record):
            reports.append(f"log {record.levelname}: {record.getMessage()}")

    recorder = _Recorder(level=logging.WARNING)
    logging.getLogger().addHandler(recorder)
    old_hooks = sys.excepthook, sys.unraisablehook
    sys.excepthook = lambda kind, value, tb: reports.append(f"{kind.__name__}: {value}")
    sys.unraisablehook = lambda args: reports.append(f"unraisable {args.exc_type.__name__}: {args.exc_value}")
    previous = qInstallMessageHandler(lambda mode, context, message: reports.append(f"Qt: {message}"))
    view = SuccessionView()
    try:
        view._min_singles_spin.setValue(1)
        _start(app, dataset, view)
        view.grab()  # paint the matrix and its color bar
        _settle_layout(view._matrix_plot, view._color_bar)
        view.grab()
        for show in range(view._show_combo.count()):  # every display of the result
            view._show_combo.setCurrentIndex(show)
            view.grab()
        assert not view._error_banner.isVisible()
        assert view._matrix_image.image is None or not np.isfinite(view._matrix_image.image).any()
        assert view._message_label.isVisible() and view._message_label.text()
    finally:
        qInstallMessageHandler(previous)
        sys.excepthook, sys.unraisablehook = old_hooks
        logging.getLogger().removeHandler(recorder)
        _close_widget(view)
    assert not reports, reports
