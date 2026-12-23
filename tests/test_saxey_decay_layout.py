"""Issue #96, layout and counting of the section "Decay channels": beside the plot (a horizontal
splitter) instead of below it, closed it takes no room, the plot stays square and as high as the
area, the tables fit without horizontal scrolling, and opening the section counts nothing -- the
"Compute" button does, and a change after a count counts again by itself."""

import time

import pytest
from gui_helpers import show_at
from test_app import _close_widget, _showing
from test_saxey_channel_table import SHOW, _app, _dataset, _shown_numbers
from test_saxey_decay_channels import F, _wait_decay, _wait_saxey

# The plot's drawing area is as square as it was before the section moved beside it: measured at
# the commit before (vertical splitter, 1500 x 800 window) 575.2 x 564.8, i.e. 10.4 px off.
SQUARE_TOLERANCE = 12


def _settle(app, rounds=120):
    for _ in range(rounds):
        app.processEvents()
        time.sleep(0.005)


def _view(app, tmp_path, size=(1500, 800), seed=0):
    from lime_apt.app.saxey_view import SaxeyView

    view = _showing(SaxeyView())
    view._view_settings.reset()
    view._mass_hi_spin.setValue(200.0)
    show_at(view, *size)
    view.set_dataset(_dataset(tmp_path, seed))
    _wait_saxey(app, view)
    _settle(app)
    return view


def _plot_box(view):
    box = view._plot.getViewBox().geometry()
    return box.width(), box.height()


def test_closed_the_section_takes_no_room_and_its_button_is_in_the_control_row(tmp_path):
    from PySide6.QtCore import Qt

    app = _app()
    view = _view(app, tmp_path)
    try:
        panel = view._decay_panel
        assert view._splitter.orientation() == Qt.Orientation.Horizontal
        assert not panel.is_expanded() and not panel.isVisible()
        header = panel.header_button()
        assert header.isVisible() and header.parent() is not panel  # in the view's control row
        assert header.mapTo(view, header.rect().topLeft()).y() < view._splitter.mapTo(view, view._splitter.rect().topLeft()).y()
        sizes = view.splitter_sizes()
        assert sizes[1] == 0 and sizes[0] == view._splitter.width()  # the plot area has the whole width
        width, height = _plot_box(view)
        assert abs(width - height) <= SQUARE_TOLERANCE  # square
    finally:
        _close_widget(view)


def test_open_the_section_is_right_of_the_plot_and_the_plot_stays_square_and_full_height(tmp_path):
    app = _app()
    view = _view(app, tmp_path)
    try:
        panel = view._decay_panel
        closed_height = view._plot.height()
        panel.set_expanded(True)
        _settle(app)
        plot_area = view._splitter.widget(0)
        left = plot_area.mapTo(view, plot_area.rect().topLeft()).x()
        right = panel.mapTo(view, panel.rect().topLeft()).x()
        assert panel.isVisible() and right >= left + plot_area.width() - 1  # beside, not below
        assert panel.mapTo(view, panel.rect().topLeft()).y() <= plot_area.mapTo(view, plot_area.rect().topLeft()).y() + 2
        width, height = _plot_box(view)
        assert abs(width - height) <= SQUARE_TOLERANCE
        # full height: the plot is as high as when the section was closed (the width is not what limits it)
        assert abs(view._plot.height() - closed_height) <= 3 and view._plot.height() >= plot_area.height() - 3
        # tables one above the other, the bar chart below them in the section's full width
        table, bars = panel._table, panel.plot_widget()
        assert panel._candidates_table.isHidden()  # no search yet
        assert table.mapTo(view, table.rect().topLeft()).y() < bars.mapTo(view, bars.rect().topLeft()).y()
        assert bars.width() >= table.width() - 2
        closed_again = None
        panel.set_expanded(False)
        _settle(app)
        closed_again = view.splitter_sizes()
        assert closed_again[1] == 0 and abs(view._plot.height() - closed_height) <= 3
    finally:
        _close_widget(view)


def test_the_divider_is_movable_to_the_sections_minimum_and_remembered(tmp_path):
    import json

    from lime_apt.app.decay_channels_panel import EXPANDED_MIN_WIDTH
    from lime_apt.app.saxey_view import MIN_PLOT_AREA_WIDTH, SaxeyView

    app = _app()
    view = _view(app, tmp_path)
    other = None
    try:
        panel = view._decay_panel
        assert view.display_splits() == ""
        panel.set_expanded(True)
        _settle(app)
        assert view.display_splits() == ""  # the program's own split is not the user's: not remembered
        plot, section = view.splitter_sizes()
        assert section > EXPANDED_MIN_WIDTH
        total = plot + section
        view._splitter.setSizes([total - 50, 50])  # dragged right as far as it goes
        view._on_splitter_moved()
        plot_big, section_small = view.splitter_sizes()
        assert section_small == EXPANDED_MIN_WIDTH and plot_big == total - EXPANDED_MIN_WIDTH
        view._splitter.setSizes([50, total - 50])  # dragged left: the plot area keeps its minimum
        view._on_splitter_moved()
        assert view.splitter_sizes()[0] == MIN_PLOT_AREA_WIDTH
        _settle(app)
        width, height = _plot_box(view)
        assert abs(width - height) <= SQUARE_TOLERANCE and width <= MIN_PLOT_AREA_WIDTH  # square, and it fits
        view._splitter.setSizes([total - 200, 200])
        view._on_splitter_moved()
        _settle(app)
        want = view.splitter_sizes()[1]
        panel.set_expanded(False)
        _settle(app)
        panel.set_expanded(True)
        _settle(app)
        assert abs(view.splitter_sizes()[1] - want) <= 2
        saved = view.display_splits()
        assert "expanded_widths" in json.loads(saved)
        other = _showing(SaxeyView())
        show_at(other, 1500, 800)
        other.set_dataset(view._dataset)
        _wait_saxey(app, other)
        other.restore_display_splits(saved)
        other._decay_panel.set_expanded(True)
        _settle(app)
        assert abs(other.splitter_sizes()[1] - want) <= 3
        other.restore_display_splits('{"expanded_widths": [0, 5]}')  # implausible: ignored
        assert abs(other.splitter_sizes()[1] - want) <= 3
        other.restore_display_splits('{"expanded": [900, 400]}')  # the old vertical split: ignored
        assert abs(other.splitter_sizes()[1] - want) <= 3
    finally:
        _close_widget(view)
        _close_widget(other)


def _counted_section(app, tmp_path, size):
    """A view of `size` with the section "Decay channels" opened for the first time and counted."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    view = _view(app, tmp_path, size=size)
    try:
        panel = view._decay_panel
        view._tracks_checkbox.setChecked(True)
        panel.set_manual_width(F)
        panel.set_expanded(True)
        panel._compute_button.click()
        _wait_decay(app, view)
        _settle(app)
    except BaseException:
        _close_widget(view)
        raise
    return view


@pytest.mark.parametrize("size", [(1500, 800), (1100, 700)])
def test_the_tables_need_no_horizontal_scrolling_in_a_section_of_ordinary_width(tmp_path, size):
    """Equally strict on every platform (issue #149): the section opened for the first time gets what
    the columns need in the font in use, the counted ones included, the square plot giving way.
    1100 x 700 is the window of the user guide's pictures, whose table scrolled before (Windows: 3
    columns); there a wide font may take the plot area down to its minimum, and only then may the
    table scroll (measured with Verdana at device pixel ratio 2: 3 px)."""
    from lime_apt.app.saxey_view import MIN_PLOT_AREA_WIDTH

    app = _app()
    view = _counted_section(app, tmp_path, size)
    try:
        panel = view._decay_panel
        plot_area = view._splitter.widget(0)
        for table in (panel._table,):
            scrolls = table.horizontalScrollBar().maximum() > 0
            assert not scrolls or (size != (1500, 800) and plot_area.width() == MIN_PLOT_AREA_WIDTH), (
                table.horizontalScrollBar().maximum(), table.horizontalHeader().length(), table.viewport().width(),
                plot_area.width(), size,
            )  # fmt: skip
        assert plot_area.width() >= MIN_PLOT_AREA_WIDTH
        width, height = _plot_box(view)
        assert abs(width - height) <= SQUARE_TOLERANCE and view._plot.width() <= plot_area.width()  # square, and it fits
        # long texts are cut at the cell and whole in the tooltip
        row = panel.row_of_channel(min(panel.shown_channels()))
        item = panel._table.item(row, 2)
        assert item.text().startswith("→") and "→" in item.toolTip() and "+" in item.toolTip()
        value = panel._table.item(row, 3)
        assert "±" in value.toolTip() and "±" not in value.text()
    finally:
        _close_widget(view)


def test_the_plot_gives_way_down_to_its_minimum_only(tmp_path):
    """In a window too narrow for plot and columns both, the plot area keeps `MIN_PLOT_AREA_WIDTH`
    and the table scrolls (issue #149: below that a scroll bar is acceptable)."""
    from lime_apt.app.saxey_view import MIN_PLOT_AREA_WIDTH

    app = _app()
    view = _counted_section(app, tmp_path, (860, 700))
    try:
        plot, section = view.splitter_sizes()
        assert plot == MIN_PLOT_AREA_WIDTH and section == view._splitter.width() - plot - view._splitter.handleWidth()
        assert view._decay_panel._table.horizontalScrollBar().maximum() > 0
    finally:
        _close_widget(view)


def test_a_divider_moved_by_hand_stays_when_the_count_widens_the_columns(tmp_path):
    """Only the program's own split follows the columns; once the user has moved the divider, a
    count keeps it (issue #149)."""
    app = _app()
    view = _view(app, tmp_path, size=(1500, 800))
    try:
        panel = view._decay_panel
        view._tracks_checkbox.setChecked(True)
        panel.set_manual_width(F)
        panel.set_expanded(True)
        _settle(app)
        total = sum(view.splitter_sizes())
        view._splitter.setSizes([total - 420, 420])  # as a drag of the handle does
        view._on_splitter_moved()
        chosen = view.splitter_sizes()
        panel._compute_button.click()
        _wait_decay(app, view)
        _settle(app)
        assert view.splitter_sizes() == chosen
        assert panel._table.horizontalScrollBar().maximum() > 0
    finally:
        _close_widget(view)


def test_the_bar_charts_x_axis_has_whole_channel_numbers_only(tmp_path):
    app = _app()
    view = _view(app, tmp_path)
    try:
        panel = view._decay_panel
        panel.set_manual_width(F)
        panel.set_expanded(True)
        panel._compute_button.click()
        _wait_decay(app, view)
        axis = panel.plot_widget().getAxis("bottom")
        for lo, hi in ((1.0, 3.0), (0.4, 3.6), (1.9, 2.1)):
            for _spacing, values in axis.tickValues(lo, hi, 300):
                assert all(float(v).is_integer() for v in values), (lo, hi, values)
        for _spacing, _values in axis.tickSpacing(1.0, 3.0, 300):
            assert float(_spacing).is_integer() and _spacing >= 1
    finally:
        _close_widget(view)


def test_the_tracks_check_box_and_the_candidates_check_box_have_two_states_only(tmp_path):
    app = _app()
    view = _view(app, tmp_path)
    try:
        panel = view._decay_panel
        assert not view._tracks_checkbox.isTristate() and not panel._show_candidates_checkbox.isTristate()
        view._tracks_checkbox.setChecked(True)
        panel.set_channel_shown(min(panel.shown_channels()), False)  # some on, some off: still two states
        from PySide6.QtCore import Qt

        assert view._tracks_checkbox.checkState() == Qt.CheckState.Checked
        assert panel._show_candidates_checkbox.checkState() == Qt.CheckState.Unchecked
    finally:
        _close_widget(view)


def test_a_header_unchecked_hides_exactly_its_parents_tracks_and_the_states_follow_both_ways(tmp_path):
    """Channels are numbered by their parent's m/n: here #1 Co2 2+ (no track), #2 AlNb 2+, #3 CoNb 2+.
    The track drawn with the number 3 is CoNb's; AlNb's header only switches #2."""
    from PySide6.QtCore import Qt

    from lime_apt.analysis.decay_tracks import DecayChannels, ion, make_channel

    app = _app()
    view = _view(app, tmp_path)
    try:
        view._tracks_checkbox.setChecked(True)
        panel = view._decay_panel
        by_parent = {c.parent.label.split()[0]: c.number for c in view.decay_channels().channels}
        assert by_parent == {"Co2": 1, "AlNb": 2, "CoNb": 3}
        alnb = next(c.parent for c in view.decay_channels().channels if c.number == 2)
        header = panel._table.item(panel.row_of_group(alnb), SHOW)
        header.setCheckState(Qt.CheckState.Unchecked)
        assert _shown_numbers(view) == [3]
        assert [label.toPlainText() for label in view._track_labels] == ["3"]
        header.setCheckState(Qt.CheckState.Checked)
        assert _shown_numbers(view) == [2, 3]
        # a channel switched by hand moves its header, in both directions
        panel._table.item(panel.row_of_channel(2), SHOW).setCheckState(Qt.CheckState.Unchecked)
        assert header.checkState() == Qt.CheckState.Unchecked and _shown_numbers(view) == [3]
        panel._table.item(panel.row_of_channel(2), SHOW).setCheckState(Qt.CheckState.Checked)
        assert header.checkState() == Qt.CheckState.Checked and _shown_numbers(view) == [2, 3]

        # a parent with three channels, drawn by the view: the header follows the channels and the channels the header
        parent = ion("Sb2Te3", 2)
        pairs = [(ion("Sb", 1), ion("SbTe3", 1)), (ion("SbTe", 1), ion("SbTe2", 1)), (ion("Te", 1), ion("Sb2Te2", 1))]
        many = DecayChannels(tuple(make_channel(k, parent, a, b) for k, (a, b) in enumerate(pairs, start=1)), {parent: (0,)})
        view._decay_channels = many
        panel.set_channels(many, True)
        view._update_decay_tracks()
        group = panel._table.item(panel.row_of_group(parent), SHOW)
        assert _shown_numbers(view) == [1, 2, 3] and group.checkState() == Qt.CheckState.Checked
        panel._table.item(panel.row_of_channel(2), SHOW).setCheckState(Qt.CheckState.Unchecked)
        assert _shown_numbers(view) == [1, 3] and group.checkState() == Qt.CheckState.PartiallyChecked
        group.setCheckState(Qt.CheckState.Unchecked)
        assert _shown_numbers(view) == [] and group.checkState() == Qt.CheckState.Unchecked
        panel._table.item(panel.row_of_channel(3), SHOW).setCheckState(Qt.CheckState.Checked)
        assert _shown_numbers(view) == [3] and group.checkState() == Qt.CheckState.PartiallyChecked
        group.setCheckState(Qt.CheckState.Checked)  # from the partial state: all on
        assert _shown_numbers(view) == [1, 2, 3]
        for n in (1, 2, 3):
            panel._table.item(panel.row_of_channel(n), SHOW).setCheckState(Qt.CheckState.Unchecked)
        assert group.checkState() == Qt.CheckState.Unchecked and _shown_numbers(view) == []
    finally:
        _close_widget(view)


def test_opening_counts_nothing_compute_does_and_a_change_after_a_count_counts_again(tmp_path):
    app = _app()
    view = _view(app, tmp_path)
    try:
        panel = view._decay_panel
        panel.set_manual_width(F)
        # before any count a change of FWHM/m counts nothing, open or closed
        panel.set_expanded(True)
        panel.set_manual_width(F * 1.05)
        panel.set_manual_width(F)
        _settle(app)
        assert view._decay_worker is None and panel.result() is None
        assert "press Compute" in panel._status.text()
        panel._compute_button.click()
        _wait_decay(app, view)
        first = panel.result()
        assert first.rel_fwhm == F
        # counted once: a new FWHM/m counts again by itself, with the section open
        panel.set_manual_width(F * 1.1)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and (panel.result() is None or panel.result().rel_fwhm != F * 1.1):
            app.processEvents()
            time.sleep(0.02)
        assert panel.result().rel_fwhm == F * 1.1 and view._decay_worker is not None
        _wait_decay(app, view)
        worker = view._decay_worker
        # back to the first value: from the cache, no worker
        panel.set_manual_width(F)
        _settle(app)
        assert panel.result() is first and view._decay_worker is worker
        # closed, a change counts nothing; opened, the result of the old settings is not shown as if it fitted
        panel.set_expanded(False)
        panel.set_manual_width(F * 1.3)
        _settle(app)
        assert view._decay_worker is worker
        panel.set_expanded(True)
        _settle(app)
        assert view._decay_worker is worker and panel.result() is None
        assert "press Compute" in panel._status.text()
        # a result counted for the settings in force is shown on opening
        panel.set_manual_width(F)
        _settle(app)
        panel.set_expanded(False)
        panel.clear()
        panel.set_expanded(True)
        assert panel.result() is first and view._decay_worker is worker
    finally:
        _close_widget(view)


def test_the_open_section_keeps_the_windows_minimum_size_within_the_limit(tmp_path):
    """With the section open beside the plot the Saxey tab still asks for no more than the window's
    limit (`test_window_size`: 850 x 400 with the window's own 118 x 33 around the page)."""
    from test_window_size import _WINDOW_SURROUND, MAX_MIN_HEIGHT, MAX_MIN_WIDTH

    app = _app()
    view = _view(app, tmp_path)
    try:
        closed = view.minimumSizeHint()
        view._decay_panel.set_expanded(True)
        _settle(app)
        hint = view.minimumSizeHint()
        assert hint.width() + _WINDOW_SURROUND[0] <= MAX_MIN_WIDTH, hint
        assert hint.height() + _WINDOW_SURROUND[1] <= MAX_MIN_HEIGHT, hint
        assert closed.width() <= hint.width()
    finally:
        _close_widget(view)


def test_status_texts_have_a_line_of_their_own_below_the_controls_without_wrapping(tmp_path):
    app = _app()
    view = _view(app, tmp_path, size=(1500, 800))
    try:
        panel = view._decay_panel
        panel.set_expanded(True)
        _settle(app)
        view._splitter.setSizes([1000, 480])  # a narrow section, dragged there
        view._on_splitter_moved()
        _settle(app)
        compute = panel._compute_button
        for label in (panel._width_label, panel._status):
            assert not label.wordWrap()
            assert label.height() <= label.fontMetrics().height() * 2  # one line, not wrapped
            # below the row of FWHM / Auto / Compute, not beside it
            assert label.mapTo(view, label.rect().topLeft()).y() >= compute.mapTo(view, compute.rect().bottomLeft()).y() - 1
        # the texts are whole in `text()` (an elided one is only cut when painted) and in the tooltip
        panel._status.setText("x " * 200)
        assert panel._status.text() == "x " * 200 and panel._status.toolTip() == "x " * 200
        assert panel._status.minimumSizeHint().width() == 0
        # both on one line, the left edge of the status right of the width label's, the full width used
        row_left = panel._width_label.mapTo(view, panel._width_label.rect().topLeft())
        row_right = panel._status.mapTo(view, panel._status.rect().topRight())
        assert abs(panel._width_label.mapTo(view, panel._width_label.rect().topLeft()).y() - panel._status.mapTo(view, panel._status.rect().topLeft()).y()) <= 2
        assert row_right.x() - row_left.x() >= panel.width() * 0.8
    finally:
        _close_widget(view)


def test_the_empty_bar_chart_says_press_compute_instead_of_showing_an_empty_axis(tmp_path):
    app = _app()
    view = _view(app, tmp_path)
    try:
        panel = view._decay_panel
        view._tracks_checkbox.setChecked(True)
        panel.set_manual_width(F)
        panel.set_expanded(True)
        _settle(app)
        assert panel.bars_hint() == "press Compute"
        item = panel.plot_widget().getPlotItem()
        assert not item.getAxis("left").isVisible() and not item.getAxis("bottom").isVisible()
        panel._compute_button.click()
        _wait_decay(app, view)
        _settle(app)
        assert panel.bars_hint() == ""  # bars: axes back
        assert item.getAxis("left").isVisible() and item.getAxis("bottom").isVisible()
        panel.clear()
        assert panel.bars_hint() == "press Compute"
    finally:
        _close_widget(view)


def test_a_collapsed_explanation_is_exactly_one_line_with_the_ellipsis_at_its_end():
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._explanation_common import CollapsibleExplanation

    app = QApplication.instance() or QApplication([])
    # The first paragraph fits the card, a second one (the Saxey view appends its tracks text so) does not.
    summary = "A short first paragraph." + "\n\n" + "and a second paragraph that is much too long " * 12
    card = CollapsibleExplanation(summary, "Details.")
    try:
        card._apply_state(False)
        card.resize(500, 100)
        card.show()
        for _ in range(10):
            app.processEvents()
        label = card._header_label
        assert not label.wordWrap() and "\n" not in label.text()
        assert label.text().endswith("…")
        # the card asks for one line of text (the label itself is stretched to the 100 px asked for)
        assert label.sizeHint().height() <= label.fontMetrics().height() + 2
        assert card.sizeHint().height() < label.fontMetrics().height() * 3
    finally:
        card.hide()
        card.deleteLater()
        from PySide6.QtCore import QCoreApplication, QEvent

        QCoreApplication.sendPostedEvents(card, QEvent.Type.DeferredDelete)


_LEFT_TEXT = "entered; estimate 3.86×10⁻³ from 3 peaks (3.59–4.21)"


def _status_geometry(panel):
    """(left label, right label, gap between them in px) in the panel's coordinates."""
    left, right = panel._width_label, panel._status
    left_edge = left.mapTo(panel, left.rect().topRight()).x() + 1
    return left, right, right.mapTo(panel, right.rect().topLeft()).x() - left_edge


def _is_whole(label) -> bool:
    return label.fontMetrics().horizontalAdvance(label.text()) <= label.contentsRect().width()


def test_the_left_status_text_has_the_width_it_needs_and_the_right_one_follows_closely(tmp_path):
    """Issue #96 (follow-up): the two texts used to share the line 2 : 3, so the left one was cut
    although the right one was short and the line had room, and a short right text left a hole."""
    app = _app()
    view = _view(app, tmp_path, size=(1500, 800))
    try:
        panel = view._decay_panel
        panel.set_expanded(True)
        view._splitter.setSizes([1020, 480])  # a section of ordinary width, dragged there
        view._on_splitter_moved()
        _settle(app)
        panel._width_label.setText(_LEFT_TEXT)
        panel._status.setText("press Compute")
        _settle(app)
        left, right, gap = _status_geometry(panel)
        assert _is_whole(left), (left.width(), left.fontMetrics().horizontalAdvance(left.text()))
        assert _is_whole(right)
        assert 6 <= gap <= 16, gap  # a normal space, not the hole of a shared line
        # nothing right of the right text is taken: the pair ends where its text does. Measured on the
        # text itself, not as a share of the line: with the fonts of the Linux workflow the two whole
        # texts alone reach 92 % of it (issue #146).
        assert right.width() == right.natural_width(), (right.width(), right.natural_width(), panel.width())
        # an empty right text: the left one still has all the room it needs
        panel._status.setText("")
        _settle(app)
        assert _is_whole(left)
    finally:
        _close_widget(view)


def test_when_both_status_texts_do_not_fit_the_left_one_is_cut_first(tmp_path):
    app = _app()
    view = _view(app, tmp_path, size=(1500, 800))
    try:
        panel = view._decay_panel
        panel.set_expanded(True)
        view._splitter.setSizes([1020, 480])  # dragged there
        view._on_splitter_moved()
        _settle(app)
        panel._width_label.setText(_LEFT_TEXT)
        panel._status.setText("F = 4.00×10⁻³; 15,407 pairs of doubles used.")
        _settle(app)
        left, right, gap = _status_geometry(panel)
        assert not _is_whole(left) and left.text() == _LEFT_TEXT and left.toolTip()  # cut when painted, text and tooltip whole
        assert _is_whole(right)  # the count's text stays whole
        assert 6 <= gap <= 16, gap
        # the line is used to its end: the right text ends where the line does
        line_end = panel._status.parentWidget().mapTo(panel, panel._status.parentWidget().rect().topRight()).x()
        assert abs(right.mapTo(panel, right.rect().topRight()).x() - line_end) <= 2
    finally:
        _close_widget(view)


def test_the_table_has_no_steps_column_and_the_doubles_tooltip_gives_the_steps(tmp_path):
    """Issue #96 (follow-up): the table is narrower by its "Steps" column; the value ("12/12") and a
    sentence on what it counts are in the tooltip of the Doubles cell of the same row. The bar
    chart's data export keeps its "steps used" column."""
    from lime_apt.app._plot_data import plot_data
    from lime_apt.app._plot_export import exportable_plots

    app = _app()
    view = _view(app, tmp_path)
    try:
        panel = view._decay_panel
        view._tracks_checkbox.setChecked(True)
        panel.set_manual_width(F)
        panel.set_expanded(True)
        panel._compute_button.click()
        _wait_decay(app, view)
        _settle(app)
        table = panel._table
        headers = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
        assert "Steps" not in headers and headers.index("Doubles") + 1 == headers.index("Band")
        result = panel.result()
        counted = [c for c in result.of(2).channels if not c.channel.degenerate]
        assert counted
        for c in counted:
            tip = table.item(panel.row_of_channel(c.channel.number), headers.index("Doubles")).toolTip()
            assert f"Steps: {c.bins_used}/{c.net.size}" in tip, tip
            assert "less than half" in tip and "±" in tip  # the sentence, and the error it had before
        entry = next(e for e in exportable_plots(view) if e.title == "Excess per decay channel")
        assert "steps used" in plot_data(entry).columns
    finally:
        _close_widget(view)


def test_the_boundary_between_plot_and_section_is_a_splitter_that_changes_the_sections_width(tmp_path):
    """Issue #96 (follow-up): a QSplitter between the Saxey plot and "Decay channels"; dragging it
    changes the section's width and the plot keeps the minimum size it asks for."""
    from PySide6.QtWidgets import QSplitter

    app = _app()
    view = _view(app, tmp_path, size=(1500, 800))
    try:
        panel = view._decay_panel
        panel.set_expanded(True)
        _settle(app)
        splitter = panel.parentWidget()
        while splitter is not None and not isinstance(splitter, QSplitter):
            splitter = splitter.parentWidget()
        assert splitter is view._splitter and splitter.orientation().name == "Horizontal"
        before = panel.width()
        total = sum(splitter.sizes())
        splitter.setSizes([total - before - 150, before + 150])  # as a drag of the handle does
        _settle(app)
        assert panel.width() > before + 100
        plot_area = splitter.widget(0)
        splitter.setSizes([10, total - 10])  # pulled as far left as it goes
        _settle(app)
        assert plot_area.width() >= plot_area.minimumSizeHint().width() > 0
    finally:
        _close_widget(view)
