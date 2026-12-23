"""Issue #103: colors of the decay tracks. One color per parent ion from a palette made for color
vision deficiencies (Okabe-Ito), the same for the track, its number, the tooltip and the mark on
the parent's row of "Decay channels"; none close to a color of the scale on display (CIEDE2000);
a rim in black or white beneath every track and a halo behind every number, candidate tracks and
structures included; a change of the scale recolors; more parents than colors repeat a color only
with another line style; the export restyles the tracks with its own scale.

Follow-up (the tracks looked white in the dark theme): pixel tests in the rendered plot, light and
dark theme, before and after "Compute" -- the middle of every track has its parent's color (before the
count as at 60 % opacity on the map's ground), the digits theirs. The pens are cosmetic, i.e. their
width counts in device pixels: at 200 % the 1.6 px line was 0.8 px of color between two of rim, and
the rim took more of the track than its color (median 54 % of the track's pixels;
(measurement script outside the repository)); before the count the tracks were grey."""

import sys

import numpy as np
import pytest
from PySide6.QtCore import Qt
from test_app import _close_widget
from test_saxey_channel_table import _app
from test_saxey_decay_channels import F, _wait_decay, _wait_saxey
from test_saxey_decay_layout import _settle, _view

from lime_apt.viz.track_palette import (
    CANDIDATES,
    LINE_STYLES,
    MIN_DELTA_E,
    OKABE_ITO,
    delta_e_2000,
    nearest_scale_distance,
    rim_color,
    srgb_to_lab,
    track_colors,
    track_styles,
)

# --- the palette, without Qt ---------------------------------------------------------------------

# Sharma, Wu & Dalal (2005), table 1: pairs 1, 7, 13, 17, 19, 25 and 34 with their CIEDE2000.
SHARMA = [
    ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
    ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
    ((50.0, 2.4900, -0.0010), (50.0, -2.4900, 0.0009), 7.1792),
    ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
    ((50.0, 2.5, 0.0), (50.0, 3.1736, 0.5854), 1.0000),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
]


@pytest.mark.parametrize(("lab1", "lab2", "expected"), SHARMA)
def test_ciede2000_reproduces_the_published_test_pairs(lab1, lab2, expected):
    assert float(delta_e_2000(lab1, lab2)) == pytest.approx(expected, abs=1e-4)
    assert float(delta_e_2000(lab2, lab1)) == pytest.approx(expected, abs=1e-4)  # symmetric


def test_lab_of_white_black_and_srgb_red():
    assert np.allclose(srgb_to_lab((255, 255, 255)), (100, 0, 0), atol=0.01)
    assert np.allclose(srgb_to_lab((0, 0, 0)), (0, 0, 0), atol=0.01)
    assert np.allclose(srgb_to_lab((255, 0, 0)), (53.24, 80.09, 67.20), atol=0.05)


def _lut(name):
    import pyqtgraph as pg

    cmap = pg.colormap.get(name) if name == "viridis" else pg.colormap.get(name, source="matplotlib")
    return np.asarray(cmap.getLookupTable(nPts=256, alpha=False), dtype=float)[:, :3]


@pytest.mark.parametrize("name", ["viridis", "RdBu_r", "berlin", "PiYG", "PRGn", "seismic", "coolwarm"])
def test_no_color_given_out_lies_near_a_color_of_the_scale(name):
    lut = _lut(name)
    kept = track_colors(lut)
    assert len(kept) >= 3, kept  # enough to tell a few parents apart without repeating
    for color_name, rgb in kept:
        assert nearest_scale_distance(rgb, lut) >= MIN_DELTA_E, (name, color_name)
    left_out = [n for n, rgb in CANDIDATES if (n, rgb) not in kept]
    for color_name, rgb in CANDIDATES:
        if color_name in left_out:
            assert nearest_scale_distance(rgb, lut) < MIN_DELTA_E


def test_the_red_blue_scale_loses_red_and_blue_viridis_yellow_and_green():
    names = {n for n, _ in track_colors(_lut("RdBu_r"))}
    assert not names & {"blue", "sky blue", "vermillion"}
    names = {n for n, _ in track_colors(_lut("viridis"))}
    assert not names & {"yellow", "bluish green"}
    assert {n for n, _ in OKABE_ITO} - {"yellow", "bluish green", "blue"} <= names


def test_rim_is_dark_on_a_light_ground_and_light_on_a_dark_one():
    assert rim_color((255, 255, 255)) == (0, 0, 0)
    assert rim_color((247, 247, 247)) == (0, 0, 0)  # RdBu_r's center
    assert rim_color((0, 0, 0)) == (255, 255, 255)
    assert rim_color((68, 1, 84)) == (255, 255, 255)  # viridis' dark end


def test_more_parents_than_colors_repeat_a_color_only_with_another_line_style():
    lut = _lut("RdBu_r")
    n_colors = len(track_colors(lut))
    parents = [f"P{k}" for k in range(n_colors * len(LINE_STYLES))]
    styles = track_styles(parents, lut, (255, 255, 255))
    looks = [(s.color, s.style) for s in styles.values()]
    assert len(set(looks)) == len(looks)  # no two alike
    assert [s.style for s in styles.values()][: n_colors] == ["solid"] * n_colors
    assert styles[f"P{n_colors}"].color == styles["P0"].color and styles[f"P{n_colors}"].style != "solid"
    assert "dash" not in LINE_STYLES  # dashed stays the candidates' style


# --- in the view -----------------------------------------------------------------------------------


def _counted_view(app, tmp_path):
    view = _view(app, tmp_path)
    view._tracks_checkbox.setChecked(True)
    panel = view._decay_panel
    panel.set_manual_width(F)
    panel.set_expanded(True)
    panel._compute_button.click()
    _wait_decay(app, view)
    _settle(app)
    panel.set_all_shown(True)
    return view


def _rgb(qcolor):
    return (qcolor.red(), qcolor.green(), qcolor.blue())


def _check_rim(label, rim):
    """The number has its rim: the glyphs' outline path behind it, filled and stroked in the rim color,
    as wide as the glyphs' text and where the text is."""
    from lime_apt.app.saxey_view import TRACK_LABEL_RIM_PX

    halo = label.halo
    assert halo.parentItem() is label and halo.zValue() < label.textItem.zValue()
    assert halo.pos() == label.textItem.pos()
    assert _rgb(halo.brush().color()) == rim and _rgb(halo.pen().color()) == rim
    assert halo.pen().widthF() == pytest.approx(2 * TRACK_LABEL_RIM_PX)
    text_rect = label.textItem.boundingRect()
    halo_rect = halo.path().boundingRect()
    assert not halo_rect.isEmpty() and halo_rect.width() <= text_rect.width() and halo_rect.height() <= text_rect.height()


def _rim_pen(item):
    """The pen of a track's rim: the shadow pen of its rim curve, which lies beneath every line."""
    return item.rim_item.opts["shadowPen"]


def _check_tracks(view):
    """Every drawn track, its number and the table's mark show its parent's style; returns the styles."""
    from lime_apt.app.decay_channels_panel import TRACK_PEN_STYLES

    styles = view.track_styles()
    panel = view._decay_panel
    assert view._track_items
    for channel, item, _x, _y in view._track_items:
        style = styles[channel.parent]
        pen = item.opts["pen"]
        assert _rgb(pen.color()) == style.color
        assert pen.style() == TRACK_PEN_STYLES[style.style]
        rim = _rim_pen(item)
        assert rim is not None and _rgb(rim.color()) == style.rim and rim.widthF() > pen.widthF()
        assert panel.parent_style(channel.parent) == style
    for label in view._track_labels:
        style = styles[label._lime_channel.parent]
        assert _rgb(label.textItem.defaultTextColor()) == style.color
        _check_rim(label, style.rim)
    return styles


def test_one_color_per_parent_the_same_on_track_number_table_and_tooltip(tmp_path):
    from PySide6.QtCore import Qt

    app = _app()
    view = _counted_view(app, tmp_path)
    try:
        styles = _check_tracks(view)
        drawn_parents = {c.parent for c, *_ in view._track_items}
        assert len(drawn_parents) >= 2
        looks = [(styles[p].color, styles[p].style) for p in drawn_parents]
        assert len(set(looks)) == len(looks)  # one look per parent
        # the mark on the header row is an icon in the track's color
        panel = view._decay_panel
        parent = next(iter(drawn_parents))
        icon = panel._table.item(panel.row_of_group(parent), 1).data(Qt.ItemDataRole.DecorationRole)
        image = icon.pixmap(28, 16).toImage()
        center = image.pixelColor(image.width() // 2, image.height() // 2)
        assert np.allclose(_rgb(center), styles[parent].color, atol=40), (_rgb(center), styles[parent].color)
        # the tooltip of a track starts its paragraph with a mark in the same color
        channel, _item, x, y = view._track_items[0]
        k = len(x) // 3
        html = view.decay_track_html_at(float(x[k]), float(y[k]))
        hex_color = "#{:02x}{:02x}{:02x}".format(*styles[channel.parent].color)
        assert html is not None and hex_color in html and f"#{channel.number}" in html
        assert view.decay_track_text_at(float(x[k]), float(y[k])).startswith(f"#{channel.number}")
    finally:
        _close_widget(view)


def test_no_track_color_near_a_color_of_the_active_scale_and_a_scale_change_recolors(tmp_path):
    app = _app()
    view = _counted_view(app, tmp_path)
    try:
        def scale():
            lut = np.asarray(view._color_bar.colorMap().getLookupTable(nPts=256, alpha=False), dtype=float)[:, :3]
            return lut

        raw = _check_tracks(view)
        for style in raw.values():
            assert nearest_scale_distance(style.color, scale()) >= MIN_DELTA_E
        # significance on the light theme's red-white-blue scale
        view._mode_combo.setCurrentIndex(1)
        _wait_saxey(app, view, timeout=60)
        for name in ("RdBu_r", "berlin", "PiYG"):
            view._colormap_combo.setCurrentText(name)
            _settle(app, 20)
            styles = _check_tracks(view)
            for style in styles.values():
                assert nearest_scale_distance(style.color, scale()) >= MIN_DELTA_E, (name, style)
                assert style.rim == rim_color(view.map_ground())
            if name == "RdBu_r":
                rdbu = styles
                assert all(s.rim == (0, 0, 0) for s in styles.values())  # white center: dark rim
            if name == "berlin":
                assert all(s.rim == (255, 255, 255) for s in styles.values())  # black center: light rim
                assert styles != rdbu  # recolored
    finally:
        _close_widget(view)


def _faded(color, ground, share=0.6):
    """`color` as it looks at opacity `share` on `ground` (computed here, not taken from the code)."""
    return tuple(round(share * c + (1 - share) * g) for c, g in zip(color, ground))


def test_tracks_not_counted_yet_have_their_parents_color_thinner_and_faded_with_the_rim(tmp_path):
    from lime_apt.app.saxey_view import TRACK_POSSIBLE_WIDTH, TRACK_WIDTH

    app = _app()
    view = _view(app, tmp_path)
    try:
        view._tracks_checkbox.setChecked(True)
        _settle(app, 10)
        assert view._decay_panel.result() is None and view._track_items
        styles, ground = view.track_styles(), view.map_ground()
        grey = view.neutral_track_style().color
        dpr = view._plot.devicePixelRatioF()
        for channel, item, _x, _y in view._track_items:
            style = styles[channel.parent]
            pen = item.opts["pen"]
            assert _rgb(pen.color()) == _faded(style.color, ground) != grey  # the parent's color, faded
            assert pen.widthF() == pytest.approx(TRACK_POSSIBLE_WIDTH * dpr) and TRACK_POSSIBLE_WIDTH < TRACK_WIDTH
            assert _rgb(_rim_pen(item).color()) == _faded(style.rim, ground)
        assert view._decay_panel._parent_styles == styles  # the table's marks already show the colors
    finally:
        _close_widget(view)


def test_every_rim_lies_beneath_every_line_and_the_numbers_above_both(tmp_path):
    """One item per track with its rim as its own shadow pen drew track by track: a later track's rim
    over the line of the one before it (the tracks of one parent run close together)."""
    app = _app()
    view = _counted_view(app, tmp_path)
    try:
        lines = [item for _c, item, _x, _y in view._track_items]
        rims = [item.rim_item for item in lines]
        assert all(r.scene() is view._plot.scene() for r in rims)
        assert max(r.zValue() for r in rims) < min(i.zValue() for i in lines)
        assert min(label.zValue() for label in view._track_labels) > max(i.zValue() for i in lines)
        assert all(r.opts["pen"].style() == Qt.PenStyle.NoPen for r in rims)  # the rim curve draws only its rim
    finally:
        _close_widget(view)


# Linux (issue #129): the window there renders at a device pixel ratio of 1.15 (Wayland, COSMIC), not
# Windows' 2, so a 0.8 px line of a track not counted yet is less than one device pixel wide and the pixel
# at its computed centre is often its rim or its edge (102 or 153 gray, or 140 off, in 1 of 4 points).
# There the best of the 3 x 3 device pixels around the centre counts, and it was at most 13 off (Windows:
# 12). Windows keeps the one pixel and 12.
_CENTRE_SEARCH = 1 if sys.platform.startswith("linux") else 0
_CENTRE_TOLERANCE = 13 if sys.platform.startswith("linux") else 12


def _centre_colors(color, rim, line_px):
    """The colors the middle of a line `line_px` device pixels wide in `color`, on its rim `rim`, can
    show: `color` itself, and for a line narrower than one device pixel `color` mixed with up to the
    share of the rim the line leaves uncovered in its best pixel (1 - `line_px`). At device pixel ratio
    1 (the virtual X server of the Linux workflow, a 100 % screen) a track not counted yet is 0.8 device
    pixels wide: its best pixel was 0.8 of its color and 0.2 of its rim, 28 and 31 off its color
    (issue #146). From 1 device pixel on (Windows at 200 %: 1.6) only `color` itself."""
    uncovered = max(0.0, 1.0 - line_px)
    return [tuple(c + t * uncovered * (r - c) for c, r in zip(color, rim)) for t in np.linspace(0.0, 1.0, 101)]


def _off(found, colors) -> float:
    """How far `found` is from the nearest of `colors` (the largest channel difference)."""
    return min(float(np.abs(np.subtract(found, c)).max()) for c in colors)


def _track_pixels(view, image_rgb=None):
    """(number, expected, found, (line width in device pixels, rim)) RGB at the centre of every drawn
    solid track, at points inside the plot away from other tracks (4 px) and numbers; and (expected,
    pixels of that color) for every number shown.
    Widget coordinates as floats: `mapFromScene` rounds to whole logical pixels, up to 2 device pixels
    off at 200 %, more than half the width of a thin line. `found` is a list: the pixel at the centre,
    and on Linux, or for a line narrower than one device pixel, the ones around it (`_CENTRE_SEARCH`)."""
    from PySide6.QtCore import QPointF

    plot = view._plot
    plot.getPlotItem().hideButtons()
    image = plot.grab().toImage()
    dpr = image.devicePixelRatio()
    vb = plot.getViewBox()
    area = vb.sceneBoundingRect()

    def at(x, y):
        return plot.viewportTransform().map(vb.mapViewToScene(QPointF(float(x), float(y))))

    def around(px, py, line_px):
        # a line narrower than one device pixel has no pixel of its own at its computed centre either
        k = max(_CENTRE_SEARCH, 1 if line_px < 1 else 0)
        cx, cy = int(px * dpr), int(py * dpr)
        found = []
        for dy in range(-k, k + 1):
            for dx in range(-k, k + 1):
                c = image.pixelColor(cx + dx, cy + dy)
                found.append((c.red(), c.green(), c.blue()))
        return found

    boxes = []
    for label in view._track_labels:
        if label.isVisible():
            r = plot.viewportTransform().mapRect(label.textItem.mapRectToScene(label.textItem.boundingRect()))
            boxes.append(r.adjusted(-3, -3, 3, 3))
    polylines = {c.number: np.array([(q.x(), q.y()) for q in (at(a, b) for a, b in zip(x[::4], y[::4]))])
                 for c, _i, x, y in view._track_items}  # fmt: skip
    centres = []
    for channel, item, _x, _y in view._track_items:
        if item.opts["pen"].style() != Qt.PenStyle.SolidLine:
            continue
        want = _rgb(item.opts["pen"].color())
        line = (item.opts["pen"].widthF(), _rgb(_rim_pen(item).color()))  # device pixels (dpr applied), rim
        for a in np.linspace(0.15, 0.85, 15):
            x, y = channel.mean_track(a)
            if not area.contains(vb.mapViewToScene(QPointF(float(x), float(y)))):
                continue
            q = at(x, y)
            others = [np.min(np.hypot(p[:, 0] - q.x(), p[:, 1] - q.y())) for n, p in polylines.items() if n != channel.number]
            if (others and min(others) < 4) or any(b.contains(q) for b in boxes):
                continue
            centres.append((channel.number, want, around(q.x(), q.y(), line[0]), line))
    digits = []
    for label in view._track_labels:
        if not label.isVisible():
            continue
        r = plot.viewportTransform().mapRect(label.textItem.mapRectToScene(label.textItem.boundingRect()))
        if not area.contains(label.textItem.mapRectToScene(label.textItem.boundingRect())):
            continue
        want = np.array(_rgb(label.textItem.defaultTextColor()))
        n = 0
        for py in range(int(r.top() * dpr), int(r.bottom() * dpr)):
            for px in range(int(r.left() * dpr), int(r.right() * dpr)):
                c = image.pixelColor(px, py)
                n += int(np.abs(np.array((c.red(), c.green(), c.blue())) - want).max() <= 12)
        digits.append((label.toPlainText(), tuple(want), n))
    return centres, digits


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_the_middle_of_every_track_and_its_digits_have_the_parents_color_before_and_after_compute(tmp_path, theme):
    from lime_apt.app import _plot_common

    app = _app()
    previous = _plot_common.get_theme()
    _plot_common.set_theme(theme)
    view = _view(app, tmp_path)
    try:
        view._tracks_checkbox.setChecked(True)
        _settle(app, 20)
        for state in ("before", "after"):
            if state == "after":
                panel = view._decay_panel
                panel.set_manual_width(F)
                panel.set_expanded(True)
                panel._compute_button.click()
                _wait_decay(app, view)
                panel.set_all_shown(True)
                _settle(app, 20)
            styles, ground = view.track_styles(), view.map_ground()
            centres, digits = _track_pixels(view)
            assert len(centres) >= 3, (state, centres)
            for number, drawn, found, (line_px, rim) in centres:
                parent = next(c.parent for c, *_ in view._track_items if c.number == number)
                expected = styles[parent].color if state == "after" else _faded(styles[parent].color, ground)
                assert drawn == expected, (theme, state, number)
                colors = _centre_colors(expected, rim, line_px)
                best = min(found, key=lambda c: _off(c, colors))
                assert _off(best, colors) <= _CENTRE_TOLERANCE, (theme, state, number, best, expected, rim, line_px)
            assert digits, (theme, state)
            for text, color, n in digits:
                assert n >= 4, (theme, state, text, color, n)  # the digit in its color, not covered by the halo
    finally:
        _close_widget(view)
        _plot_common.set_theme(previous)


def test_candidate_and_structure_tracks_are_dashed_grey_with_a_rim(tmp_path):
    from PySide6.QtCore import Qt
    from test_saxey_candidate_list import _search_and_view

    app = _app()
    search, view = _search_and_view(app, tmp_path)
    try:
        view._decay_panel.set_expanded(True)
        view._show_candidates(search)
        _settle(app, 10)
        drawn = [i for i in view._candidate_items if hasattr(i, "_lime_candidate")]
        assert drawn
        neutral = view.neutral_track_style()
        for item in drawn:
            assert item.opts["pen"].style() == Qt.PenStyle.DashLine
            assert _rgb(_rim_pen(item).color()) == neutral.rim
        for label in view._candidate_labels.values():
            _check_rim(label, neutral.rim)
    finally:
        _close_widget(view)


def test_the_light_export_draws_the_tracks_for_its_own_scale_and_sets_them_back(tmp_path):
    """In the light export style the significance map takes the light theme's scale (RdBu_r, white
    center) whatever the screen shows; the tracks are drawn with colors and rims for that scale and
    are the screen's again afterwards."""
    from lime_apt.app import _plot_common
    from lime_apt.app._plot_export import (
        LIGHT_STYLE,
        PNG,
        ExportSettings,
        exportable_plots,
        render_plot,
    )

    app = _app()
    previous = _plot_common.get_theme()
    _plot_common.set_theme(_plot_common.DARK)
    view = _counted_view(app, tmp_path)
    try:
        view._mode_combo.setCurrentIndex(1)
        _wait_saxey(app, view, timeout=60)
        _settle(app, 20)
        screen = _check_tracks(view)
        assert view._colormap_combo.currentText() == "berlin"
        seen = {}

        def describe(*_args):
            seen["styles"] = _check_tracks(view)
            seen["scale"] = view._colormap_combo.currentText()
            seen["halo_widths"] = [label.halo.pen().widthF() for label in view._track_labels]
            seen["widths"] = [(item.opts["pen"].widthF(), _rim_pen(item).widthF()) for _c, item, _x, _y in view._track_items]
            return {}

        entries = exportable_plots(view)
        entry = next((e for e in entries if "Saxey" in e.title), None)
        assert entry is not None, [e.title for e in entries]
        render_plot(entry, ExportSettings(style=LIGHT_STYLE, fmt=PNG, dpi=100), describe=describe)
        assert seen["scale"] == "RdBu_r"
        assert all(s.rim == (0, 0, 0) for s in seen["styles"].values())
        assert all(rim > line for line, rim in seen["widths"])  # the rim scaled with the line
        # the number's halo is a size of its text and stays as wide as on screen
        from lime_apt.app.saxey_view import TRACK_LABEL_RIM_PX

        assert all(w == pytest.approx(2 * TRACK_LABEL_RIM_PX) for w in seen["halo_widths"]), seen["halo_widths"]
        _settle(app, 10)
        assert _check_tracks(view) == screen  # back as on screen
    finally:
        _close_widget(view)
        _plot_common.set_theme(previous)


def _svg_texts(path):
    """The text of every <text> element of an SVG (its tspans joined), read with an XML parser."""
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    return ["".join(el.itertext()).strip() for el in root.iter("{http://www.w3.org/2000/svg}text")]


def _svg_path_count(path):
    import xml.etree.ElementTree as ET

    return sum(1 for _ in ET.parse(path).getroot().iter("{http://www.w3.org/2000/svg}path"))


def test_the_svg_has_one_text_element_per_track_number_and_the_halo_is_no_text(tmp_path):
    """Issue #103: the halo behind a number was a second text, which showed in the SVG as a second
    <text> with the same digits under the number. In the export the halo is a path; every drawn
    number is exactly one <text> element (the axis' ticks are the same with and without tracks)."""
    from collections import Counter

    from lime_apt.app._plot_export import (
        LIGHT_STYLE,
        SVG,
        ExportSettings,
        export_plot,
        exportable_plots,
    )

    app = _app()
    view = _counted_view(app, tmp_path)
    try:
        _settle(app, 20)
        entry = next(e for e in exportable_plots(view) if "Saxey" in e.title)
        settings = ExportSettings(width_mm=100.0, height_mm=100.0, style=LIGHT_STYLE, fmt=SVG)
        drawn = Counter(label.toPlainText() for label in view._track_labels if label.isVisible())
        assert drawn, "the test needs numbers on the map"
        with_tracks = Counter(_svg_texts(export_plot(entry, tmp_path / "with", settings)[0]))
        view._tracks_checkbox.setChecked(False)
        _settle(app, 20)
        without = Counter(_svg_texts(export_plot(entry, tmp_path / "without", settings)[0]))
        assert with_tracks - without == drawn, (with_tracks - without, drawn)
        # the halo is in the file, as a path per number (before, it was no element at all)
        assert _svg_path_count(tmp_path / "with.svg") >= _svg_path_count(tmp_path / "without.svg") + sum(drawn.values())
    finally:
        _close_widget(view)


def test_a_change_of_the_pixel_ratio_redraws_the_tracks_at_once_with_their_logical_widths(tmp_path, monkeypatch):
    """Issue #103: the pens are cosmetic, as wide in *device* pixels as set, so their width is the
    logical width times the plot's device pixel ratio. A window dragged to a screen of another scale
    kept the widths of the old ratio until something redrew the tracks. The view redraws them when
    Qt reports the change (`QEvent.DevicePixelRatioChange`, or the window's `screenChanged`); simulated
    here by the plot answering with another ratio."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.saxey_view import TRACK_RIM_PX, TRACK_WIDTH

    app = _app()
    view = _counted_view(app, tmp_path)
    try:
        _settle(app, 10)

        def widths():
            drawn = [(item, w) for _c, item, _x, _y in view._track_items for w in (item.opts["pen"].widthF(),)]
            rims = [item.rim_item.opts["shadowPen"].widthF() for item, _w in drawn]
            return [w for _i, w in drawn], rims

        before = view._plot.devicePixelRatioF()
        line_before, _rim_before = widths()
        assert line_before and all(w == pytest.approx(TRACK_WIDTH * before) for w in line_before)
        for new, how in ((before * 1.5, "event"), (before, "signal")):
            monkeypatch.setattr(view._plot, "devicePixelRatioF", lambda new=new: new)
            if how == "event":
                QApplication.sendEvent(view, QEvent(QEvent.Type.DevicePixelRatioChange))
            else:
                view._on_screen_changed(None)
            line, rim = widths()
            assert all(w == pytest.approx(TRACK_WIDTH * new) for w in line), (how, line, new)
            assert all(r == pytest.approx((TRACK_WIDTH + 2 * TRACK_RIM_PX) * new) for r in rim), (how, rim, new)
        # no change of the ratio: nothing is drawn anew
        items = [item for _c, item, _x, _y in view._track_items]
        view._on_screen_changed(None)
        assert [item for _c, item, _x, _y in view._track_items] == items
    finally:
        _close_widget(view)
