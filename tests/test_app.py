"""Tests for lime_apt.app; skipped when PySide6 is not installed."""

import gc
import itertools

import pytest
from gui_helpers import show_at
from synthetic import make_epos_file

pytest.importorskip("PySide6")


def test_import_main_window():
    import lime_apt.app.main_window  # noqa: F401


def test_import_main():
    import lime_apt.app.main  # noqa: F401


def test_import_pme_volume_view():
    import lime_apt.app.pme_volume_view  # noqa: F401


def test_import_gl_volume_common():
    import lime_apt.app._gl_volume_common  # noqa: F401


def test_import_interface_view():
    import lime_apt.app.interface_view  # noqa: F401


def test_import_detector_view():
    import lime_apt.app.detector_view  # noqa: F401


def test_import_composition_view():
    import lime_apt.app.composition_view  # noqa: F401


def test_import_coevaporation_view():
    import lime_apt.app.coevaporation_view  # noqa: F401


def test_import_pulse_statistics_view():
    import lime_apt.app.pulse_statistics_view  # noqa: F401


def test_import_correlations_view():
    import lime_apt.app.correlations_view  # noqa: F401


def test_import_species_selector_view():
    import lime_apt.app.species_selector_view  # noqa: F401


def test_update_truncated_item_tooltips_sets_tooltip_only_when_text_does_not_fit():
    """`update_truncated_item_tooltips` must set an item's tooltip to its own full text only once
    that text is wider than the list's current viewport — never for an item that already fits, a
    tooltip repeating what's already visible being exactly the nuisance this function exists to
    avoid (see its docstring) — and it must clear a stale tooltip again once the list is widened
    back out, rather than only ever add one."""
    from PySide6.QtWidgets import QApplication, QListWidget, QListWidgetItem

    from lime_apt.app._widget_common import update_truncated_item_tooltips

    QApplication.instance() or QApplication([])

    list_widget = QListWidget()
    try:
        list_widget.addItem(QListWidgetItem("short"))
        list_widget.addItem(QListWidgetItem("a fairly long label that will not fit a narrow column"))
        list_widget.resize(400, 200)
        list_widget.show()
        QApplication.processEvents()

        update_truncated_item_tooltips(list_widget)
        assert list_widget.item(0).toolTip() == ""
        assert list_widget.item(1).toolTip() == ""  # both fit at this width

        list_widget.resize(100, 200)
        QApplication.processEvents()
        update_truncated_item_tooltips(list_widget)
        assert list_widget.item(0).toolTip() == ""  # "short" still fits
        assert list_widget.item(1).toolTip() == "a fairly long label that will not fit a narrow column"

        list_widget.resize(400, 200)
        QApplication.processEvents()
        update_truncated_item_tooltips(list_widget)
        assert list_widget.item(1).toolTip() == ""  # stale tooltip cleared once it fits again
    finally:
        _close_widget(list_widget)


def test_truncation_aware_list_widget_updates_tooltips_on_resize():
    """`TruncationAwareListWidget` must re-run the tooltip check from its own `resizeEvent`, the
    "the list's width changed" half of keeping tooltips accurate (the other half — items added or
    the list repopulated — is still the caller's job, see update_item_tooltips's docstring)."""
    from PySide6.QtWidgets import QApplication, QListWidgetItem

    from lime_apt.app._widget_common import TruncationAwareListWidget

    QApplication.instance() or QApplication([])

    list_widget = TruncationAwareListWidget()
    try:
        list_widget.addItem(QListWidgetItem("a fairly long label that will not fit a narrow column"))
        list_widget.resize(400, 200)
        list_widget.show()
        QApplication.processEvents()
        assert list_widget.item(0).toolTip() == ""

        list_widget.resize(100, 200)
        QApplication.processEvents()
        assert list_widget.item(0).toolTip() == "a fairly long label that will not fit a narrow column"
    finally:
        _close_widget(list_widget)


def _isolate_collapsible_explanation_state(monkeypatch):
    """Give a test its own throwaway settings store and a clean shared expanded/instances registry.

    `tests/conftest.py`'s `_isolate_qsettings` already keeps `make_settings()` off the real
    per-user store; this fixture additionally replaces it with a plain in-memory fake so these
    tests don't do real (if redirected) file I/O, and resets the shared `_expanded`/`_instances`
    module state so it can't leak to whichever other test in this file happens to run afterwards
    — both are process-wide module state in `_explanation_common.py` by design (that's the point
    of the module — see its docstring).
    """
    import lime_apt.app._explanation_common as explanation_common

    store: dict = {}

    class _FakeSettings:
        def value(self, key, default=None, type=None):
            value = store.get(key, default)
            return type(value) if type is not None else value

        def setValue(self, key, value) -> None:
            store[key] = value

    monkeypatch.setattr(explanation_common, "make_settings", lambda: _FakeSettings())
    monkeypatch.setattr(explanation_common, "_expanded", None)
    monkeypatch.setattr(explanation_common, "_instances", [])
    return explanation_common


@pytest.mark.parametrize(
    "summary",
    [
        "Observed vs. expected species combinations for events of the selected multiplicity.",
        "Per-ion quantities, e.g. standing voltage, binned against each other.",
    ],
)
def test_collapsible_explanation_header_is_the_given_summary_even_with_abbreviations(
    monkeypatch, summary
):
    """Regression: the header used to be the text's first sentence, found by sentence
    detection that broke at abbreviations -- coevaporation_view.py's header ended at
    "Observed vs." with the rest of that sentence pushed into the body. The header is now
    the summary passed in, verbatim, collapsed (wide enough not to elide) and expanded;
    the body is the details passed in, verbatim."""
    import html
    import re

    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    _isolate_collapsible_explanation_state(monkeypatch)
    from lime_apt.app._explanation_common import CollapsibleExplanation

    QApplication.instance() or QApplication([])

    details = "First detail sentence, e.g. with an abbreviation. Second detail sentence."
    widget = CollapsibleExplanation(summary, details)
    try:
        widget.resize(1200, 100)
        widget.show()
        QApplication.processEvents()

        assert not widget.is_expanded()
        assert widget._header_label.text() == summary

        QTest.mouseClick(widget._header_row, Qt.MouseButton.LeftButton)
        QApplication.processEvents()
        assert widget.is_expanded()
        assert widget._header_label.text() == summary
        body_plain = html.unescape(re.sub("<[^>]+>", "", widget._body_label.text()))
        assert body_plain == details
    finally:
        _close_widget(widget)


def test_collapsible_explanation_without_details_has_no_chevron_and_shows_the_full_summary(monkeypatch):
    """No details means nothing to reveal: no chevron, a click does nothing, and the summary is
    shown in full (word-wrapped, never elided) even when the card is too narrow for one line."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    _isolate_collapsible_explanation_state(monkeypatch)
    from lime_apt.app._explanation_common import CollapsibleExplanation

    QApplication.instance() or QApplication([])

    summary = "Symmetrized histogram of mass-to-charge pairs within multi-hit events."
    widget = CollapsibleExplanation(summary)
    try:
        widget.resize(160, 100)
        widget.show()
        QApplication.processEvents()

        assert not widget.has_details()
        assert not widget._chevron.isVisible()
        assert widget._header_label.text() == summary

        QTest.mouseClick(widget._header_row, Qt.MouseButton.LeftButton)
        assert not widget.is_expanded()
        assert not widget._body_container.isVisible()
    finally:
        _close_widget(widget)


def test_collapsible_explanation_chevron_and_click_toggle_when_there_are_details(monkeypatch):
    """With details, the chevron is visible at any width, and a click anywhere on the header row
    (not just the chevron glyph) toggles the divider and the details below."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    _isolate_collapsible_explanation_state(monkeypatch)
    from lime_apt.app._explanation_common import CollapsibleExplanation

    QApplication.instance() or QApplication([])

    widget = CollapsibleExplanation("Short summary.", "Details with more to say.")
    try:
        widget.resize(1200, 100)
        widget.show()
        QApplication.processEvents()

        assert widget.has_details()
        assert widget._chevron.isVisible()
        assert not widget._body_container.isVisible()

        QTest.mouseClick(widget._header_row, Qt.MouseButton.LeftButton)
        assert widget.is_expanded()
        assert widget._body_container.isVisible()
        assert widget._divider.isVisible()

        QTest.mouseClick(widget._header_row, Qt.MouseButton.LeftButton)
        assert not widget.is_expanded()
        assert not widget._body_container.isVisible()
    finally:
        _close_widget(widget)


def test_collapsible_explanation_collapsed_header_elides_a_summary_too_long_for_the_card(monkeypatch):
    """Collapsed, a summary wider than the card is elided (the full summary is one click away);
    expanded, it is shown in full, word-wrapped."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    _isolate_collapsible_explanation_state(monkeypatch)
    from lime_apt.app._explanation_common import CollapsibleExplanation

    QApplication.instance() or QApplication([])

    summary = "Observed versus expected species combinations for events of the selected multiplicity."
    widget = CollapsibleExplanation(summary, "Details.")
    try:
        widget.resize(250, 100)
        widget.show()
        QApplication.processEvents()

        header = widget._header_label.text()
        assert header != summary
        assert header.endswith("…")

        QTest.mouseClick(widget._header_row, Qt.MouseButton.LeftButton)
        QApplication.processEvents()
        assert widget._header_label.text() == summary
    finally:
        _close_widget(widget)


@pytest.mark.parametrize("card_width", [600, 1000, 1600, 2400])
def test_collapsible_explanation_body_is_left_aligned_and_grows_with_the_card(monkeypatch, card_width):
    """The expanded details start at the header text's left edge (not centered in the card), and
    their width limit is 75% of the card width, at most 1400 px -- so they grow with the window
    instead of stopping at the old fixed 900 px. With enough text to fill every line, the text
    reaches that limit exactly. The scroll area spans the card: its scroll bar is at the card's right
    edge, not in the middle of the text."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    _isolate_collapsible_explanation_state(monkeypatch)
    from lime_apt.app._explanation_common import CollapsibleExplanation

    QApplication.instance() or QApplication([])

    details = " ".join(f"word{i}" for i in range(400)) + "."
    widget = CollapsibleExplanation("Summary.", details)
    try:
        show_at(widget, card_width, 600)
        QTest.mouseClick(widget._header_row, Qt.MouseButton.LeftButton)
        QApplication.processEvents()
        assert widget.is_expanded()

        scroll = widget._body_scroll
        label = widget._body_label
        header_left = widget._header_label.mapTo(widget, QPoint(0, 0)).x()
        assert scroll.mapTo(widget, QPoint(0, 0)).x() == header_left
        assert label.mapTo(widget, QPoint(0, 0)).x() == header_left

        limit = min(round(widget.width() * 0.75), 1400)
        assert label.width() <= limit
        assert label.width() == min(limit, scroll.viewport().width())
        # the scroll area fills the row, and its scroll bar ends at the card's right margin
        container_left = widget._body_container.mapTo(widget, QPoint(0, 0)).x()
        assert scroll.width() == widget._body_container.width() - (header_left - container_left)
        bar = scroll.verticalScrollBar()
        assert bar.isVisible()
        right_margin = widget.layout().contentsMargins().right()
        assert abs(bar.mapTo(widget, bar.rect().topRight()).x() + 1 - (widget.width() - right_margin)) <= 1
    finally:
        _close_widget(widget)


def _expand(widget):
    """Make a card shown on its own expanded: a click on its header, unless it is expanded already (the
    state is shared by every card of the process)."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    if not widget.is_expanded():
        QTest.mouseClick(widget._header_row, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    assert widget.is_expanded()


def test_a_long_explanation_is_at_most_nine_lines_tall_and_scrolls_to_its_last_paragraph(monkeypatch):
    from PySide6.QtWidgets import QApplication

    _isolate_collapsible_explanation_state(monkeypatch)
    from lime_apt.app._explanation_common import BODY_LINES, CollapsibleExplanation

    QApplication.instance() or QApplication([])

    paragraphs = [f"Paragraph {i} " + " ".join(f"word{i}_{k}" for k in range(60)) + "." for i in range(8)]
    paragraphs[-1] = "The last paragraph. " + paragraphs[-1]
    widget = CollapsibleExplanation("Summary.", "\n\n".join(paragraphs))
    try:
        widget.resize(900, 700)
        widget.show()
        QApplication.processEvents()
        _expand(widget)

        scroll = widget._body_scroll
        line = widget._body_label.fontMetrics().height() * 1.4
        assert BODY_LINES == 9
        assert widget.max_body_height() == round(9 * line)
        assert scroll.height() == widget.max_body_height()  # the text is longer: exactly the limit
        bar = scroll.verticalScrollBar()
        assert bar.maximum() > 0 and bar.isVisible()
        # wrapped, never scrolled sideways
        assert scroll.horizontalScrollBar().maximum() == 0 and not scroll.horizontalScrollBar().isVisible()
        assert widget._body_label.wordWrap()

        # the first paragraph is in view at the top, the last one is reached by scrolling down
        assert bar.value() == 0
        bar.setValue(bar.maximum())
        QApplication.processEvents()
        assert bar.value() + scroll.viewport().height() >= widget._body_label.height()
        label_bottom_in_view = widget._body_label.height() - bar.value()
        assert label_bottom_in_view <= scroll.viewport().height()
        # the card asks for header, divider and the limited details, not for the whole text
        assert widget.sizeHint().height() < scroll.height() + 120
        assert widget.sizeHint().height() < widget._body_label.height()
    finally:
        _close_widget(widget)


def test_the_band_gives_way_to_two_lines_in_a_short_window_before_the_minimum_size_rises(monkeypatch):
    """Nine lines is the height it asks for and the most it takes, two lines the least: the card's
    minimum size hint is the difference smaller than its size hint, and a card made only as tall as
    that minimum shows the details two lines tall, scrolling."""
    from PySide6.QtWidgets import QApplication

    _isolate_collapsible_explanation_state(monkeypatch)
    from lime_apt.app._explanation_common import MIN_BODY_LINES, CollapsibleExplanation

    QApplication.instance() or QApplication([])

    widget = CollapsibleExplanation("Summary.", "\n\n".join([" ".join(f"word{k}" for k in range(80))] * 6))
    try:
        show_at(widget, 900, 700)
        _expand(widget)
        scroll = widget._body_scroll
        assert scroll.height() == widget.max_body_height()
        assert MIN_BODY_LINES == 2
        assert widget.min_body_height() == round(2 * 1.4 * widget._body_label.fontMetrics().height())
        saved = widget.max_body_height() - widget.min_body_height()
        assert saved > 60
        assert widget.sizeHint().height() - widget.minimumSizeHint().height() == saved

        widget.resize(900, widget.minimumSizeHint().height())
        QApplication.processEvents()
        assert scroll.height() == widget.min_body_height()
        assert scroll.verticalScrollBar().maximum() > 0  # still all there, by scrolling
        assert widget.height() == widget.minimumSizeHint().height()
        # given room again, it comes back to its height
        widget.resize(900, 700)
        QApplication.processEvents()
        assert scroll.height() == widget.max_body_height()
    finally:
        _close_widget(widget)


def test_a_short_explanation_makes_the_card_exactly_as_tall_as_it_needs_with_no_empty_space(monkeypatch):
    from PySide6.QtWidgets import QApplication

    _isolate_collapsible_explanation_state(monkeypatch)
    from lime_apt.app._explanation_common import CollapsibleExplanation

    QApplication.instance() or QApplication([])

    widget = CollapsibleExplanation("Summary.", "First paragraph, short.\n\nSecond paragraph, short too.")
    try:
        widget.resize(900, 700)
        widget.show()
        QApplication.processEvents()
        _expand(widget)

        scroll = widget._body_scroll
        assert scroll.height() < widget.max_body_height() // 2
        assert scroll.height() == widget._body_label.height()  # no empty strip below the text
        assert scroll.verticalScrollBar().maximum() == 0 and not scroll.verticalScrollBar().isVisible()
        assert scroll.horizontalScrollBar().maximum() == 0
        short_card = widget.sizeHint().height()
        assert short_card < scroll.height() + 100  # header, divider, margins and the text: nothing more
        # more text: the card grows with it, up to the limit
        widget.set_text("Summary.", "\n\n".join(["Some more text " * 12] * 3))
        QApplication.processEvents()
        assert widget.sizeHint().height() > short_card
        assert scroll.height() == widget._body_label.height() <= widget.max_body_height()
    finally:
        _close_widget(widget)


def test_a_short_explanation_in_a_layout_with_room_to_spare_is_not_stretched(monkeypatch):
    """The 3D PME view's expanded band showed its four lines in the middle of a band several times
    as tall: the layout gave the card the height of the window left over, and the details area,
    fixed to the text's height, sat centered in it. The card is at most as tall as it needs."""
    from PySide6.QtWidgets import QApplication, QSizePolicy, QVBoxLayout, QWidget

    _isolate_collapsible_explanation_state(monkeypatch)
    from lime_apt.app._explanation_common import CollapsibleExplanation

    QApplication.instance() or QApplication([])

    host = QWidget()
    layout = QVBoxLayout(host)
    card = CollapsibleExplanation("Summary.", "One short paragraph.\n\nAnother short one.")
    layout.addWidget(card)
    filler = QWidget()
    filler.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
    filler.setFixedHeight(10)
    layout.addWidget(filler)  # nothing in the layout takes the room: it would all go to the card
    try:
        host.resize(900, 900)
        host.show()
        QApplication.processEvents()
        _expand(card)
        QApplication.processEvents()
        assert card.height() == card.sizeHint().height()
        assert card._body_scroll.height() == card._body_label.height()  # no empty strip around the text
        assert card._body_container.height() == card._body_scroll.height()
    finally:
        _close_widget(host)


def test_the_expanded_explanation_is_never_taller_than_its_content_in_any_view(monkeypatch):
    """The same in every view that shows its card without a dataset (the others keep it in a content
    area that is hidden until a dataset with ranges is loaded: the class-level rule above covers
    them, and the field view is checked with a dataset in test_field_view.py)."""
    import importlib
    import time

    from PySide6.QtWidgets import QApplication

    _isolate_collapsible_explanation_state(monkeypatch)
    app = QApplication.instance() or QApplication([])
    paths = [
        "coevaporation_view.CoevaporationView",
        "composition_view.CompositionView",
        "correlations_view.CorrelationsView",
        "detector_view.DeadTimeView",
        "detector_view.PairCorrelationView",
        "interface_view.InterfaceView",
        "pme_volume_view.PmeVolumeView",
        "pulse_statistics_view.PulseStatisticsView",
    ]
    for path in paths:
        module_name, class_name = path.split(".")
        view = getattr(importlib.import_module(f"lime_apt.app.{module_name}"), class_name)()
        try:
            view.resize(1400, 1000)
            view.show()
            card = view._explanation_label
            assert card.has_details(), path
            card._apply_state(True)
            deadline = time.monotonic() + 0.4
            while time.monotonic() < deadline:
                app.processEvents()
            assert card.isVisible() and card.height() <= card.sizeHint().height(), (path, card.height(), card.sizeHint().height())
            assert card._body_container.height() == card._body_scroll.height(), path
        finally:
            _close_widget(view)


def test_the_height_limit_follows_the_font_not_pixels(monkeypatch):
    from PySide6.QtWidgets import QApplication

    _isolate_collapsible_explanation_state(monkeypatch)
    from lime_apt.app._explanation_common import CollapsibleExplanation

    QApplication.instance() or QApplication([])

    small, large = CollapsibleExplanation("S.", "x"), CollapsibleExplanation("S.", "x")
    try:
        font = large._body_label.font()
        font.setPointSizeF(font.pointSizeF() * 2)
        large._body_label.setFont(font)
        assert large.max_body_height() > 1.6 * small.max_body_height()
    finally:
        _close_widget(small)
        _close_widget(large)


def test_the_expanded_explanation_of_the_views_with_long_texts_is_limited_and_reachable(monkeypatch):
    """The field view's text (seven paragraphs) and the interface view's (four), expanded in a narrow
    window: the band is at most the limit tall, the last paragraph can be scrolled to."""
    from PySide6.QtGui import QTextDocument
    from PySide6.QtWidgets import QApplication

    _isolate_collapsible_explanation_state(monkeypatch)
    from lime_apt.app._explanation_common import CollapsibleExplanation
    from lime_apt.app.field_view import FieldView
    from lime_apt.app.interface_view import InterfaceView

    QApplication.instance() or QApplication([])

    for view_class in (FieldView, InterfaceView):
        view = view_class()
        # a card of its own with the view's texts: the view's own card is not laid out while the
        # view is not shown
        card = CollapsibleExplanation(view._explanation_label._summary, view._explanation_label._details)
        try:
            card.resize(700, 400)
            card.show()
            QApplication.processEvents()
            _expand(card)
            scroll = card._body_scroll
            assert scroll.height() <= card.max_body_height(), view_class
            assert scroll.verticalScrollBar().maximum() > 0, view_class  # long enough to scroll
            document = QTextDocument()
            document.setHtml(card._body_label.text())
            last = document.lastBlock().text()
            assert len(last) > 20
            scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
            assert scroll.verticalScrollBar().value() + scroll.viewport().height() >= card._body_label.height()
        finally:
            _close_widget(card)
            _close_widget(view)


def test_collapsible_explanation_blank_lines_in_details_become_spaced_paragraphs(monkeypatch):
    """A blank line in the details starts a new paragraph: the rendered body has one text block
    per paragraph, with their text intact, and space below every paragraph but the last.
    InterfaceView's details are split this way into five paragraphs (interface, fit
    assessment, proxigram, isosurface mode, error bars), followed by the code reference of its tab
    as a sixth (issue #36, #109)."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QTextDocument
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    _isolate_collapsible_explanation_state(monkeypatch)
    from lime_apt.app._explanation_common import CollapsibleExplanation
    from lime_apt.app.interface_view import InterfaceView

    QApplication.instance() or QApplication([])

    def rendered_blocks(widget):
        document = QTextDocument()
        document.setHtml(widget._body_label.text())
        block, blocks = document.begin(), []
        while block.isValid():
            blocks.append((block.text(), block.blockFormat().bottomMargin()))
            block = block.next()
        return blocks

    widget = CollapsibleExplanation("Summary.", "First paragraph,\nstill first.\n\n  Second paragraph.  ")
    try:
        widget.resize(800, 300)
        widget.show()
        QTest.mouseClick(widget._header_row, Qt.MouseButton.LeftButton)
        QApplication.processEvents()

        blocks = rendered_blocks(widget)
        assert [text for text, _ in blocks] == ["First paragraph, still first.", "Second paragraph."]
        assert blocks[0][1] > 0
        assert blocks[1][1] == 0

        # since issue #109 one more paragraph, on the isosurface mode, before the error bars; since
        # issue #118 the link to the user guide after the code reference, set apart by its top margin;
        # since issue #127 one on the cylinder ROI before the error bars
        interface_view = InterfaceView()
        try:
            interface_card = interface_view._explanation_label
            interface_blocks = rendered_blocks(interface_card)
            assert len(interface_blocks) == 8
            assert interface_blocks[0][0].startswith('"Field"')
            assert interface_blocks[1][0].startswith("Drag to rotate")
            assert interface_blocks[2][0].startswith("Once a plane is fit")
            assert interface_blocks[3][0].startswith('"Mode: Isosurface" keeps the surface itself')
            assert interface_blocks[4][0].startswith('"Profile: Cylinder ROI" takes the profile along a cylinder')
            assert interface_blocks[5][0].startswith("Error bars are statistical errors taken over events")
            assert interface_blocks[6][0].startswith("Computed in: lime_apt.analysis.interface.")
            assert interface_blocks[5][1] > 0 and interface_blocks[6][1] == 0
            assert interface_blocks[7][0] == "User guide: Interface" and interface_blocks[7][1] == 0
            document = QTextDocument()
            document.setHtml(interface_card._body_label.text())
            assert document.lastBlock().blockFormat().topMargin() > 0
        finally:
            _close_widget(interface_view)
    finally:
        _close_widget(widget)


def test_collapsible_explanation_expanded_state_is_shared_across_instances(monkeypatch):
    """Issue #33-adjacent request: expanding one view's explanation must expand every other view's,
    both for instances already alive and for ones created afterwards (the persisted half, since a
    freshly created view must pick up whatever the last toggle anywhere left the shared state at).
    Every instance gets details, since only a card with details toggles on a header click."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    _isolate_collapsible_explanation_state(monkeypatch)
    from lime_apt.app._explanation_common import CollapsibleExplanation

    QApplication.instance() or QApplication([])

    texts = ("Summary.", "Details to reveal.")
    a = CollapsibleExplanation(*texts)
    b = None
    c = None
    try:
        b = CollapsibleExplanation(*texts)
        for widget in (a, b):
            widget.resize(300, 100)
            widget.show()
        QApplication.processEvents()
        assert not a.is_expanded()
        assert not b.is_expanded()

        QTest.mouseClick(a._header_row, Qt.MouseButton.LeftButton)
        assert b.is_expanded()

        c = CollapsibleExplanation(*texts)  # created after the toggle -- must pick up the shared state
        assert c.is_expanded()

        QTest.mouseClick(a._header_row, Qt.MouseButton.LeftButton)
        assert not b.is_expanded()
        assert not c.is_expanded()
    finally:
        _close_widget(c)
        _close_widget(b)
        _close_widget(a)


def test_collapsible_explanation_state_belongs_to_the_settings_store(tmp_path):
    """The shared expanded state is kept in memory, read from the settings once: a new settings store
    (`isolate_settings`, as `packaging/guide_screenshots.py` gives every shot) is read afresh. A card
    opened in one store must not open the cards of the next, which has nothing stored."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._explanation_common import CollapsibleExplanation
    from lime_apt.app._settings_common import isolate_settings

    QApplication.instance() or QApplication([])
    texts = ("Summary.", "Details to reveal.")
    isolate_settings(tmp_path / "first")
    a = CollapsibleExplanation(*texts)
    b = None
    try:
        a.resize(300, 100)
        a.show()
        QApplication.processEvents()
        if not a.is_expanded():
            QTest.mouseClick(a._header_row, Qt.MouseButton.LeftButton)
        assert a.is_expanded()

        isolate_settings(tmp_path / "second")
        b = CollapsibleExplanation(*texts)
        assert not b.is_expanded(), "a card in a new settings store took the state of the old one"
    finally:
        _close_widget(b)
        _close_widget(a)


def test_every_view_explanation_label_uses_collapsible_explanation():
    """Every view with an explanatory text (the inventory behind this widget's introduction) must
    use CollapsibleExplanation, not a plain QLabel -- listed explicitly here so a future view added
    without noticing this convention shows up as a gap instead of silently reverting to the old,
    always-expanded QLabel. mass_spectrum_view.py and species_selector_view.py are deliberately
    excluded: the former has no explanatory text, and the latter deliberately has none (see its own
    module docstring). composition_view.py used to have two separate CollapsibleExplanation
    blocks (one before the species table, one before the element table); merged into the single
    `_explanation_label` below, covering both."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._explanation_common import CollapsibleExplanation
    from lime_apt.app.coevaporation_view import CoevaporationView
    from lime_apt.app.composition_view import CompositionView
    from lime_apt.app.correlations_view import CorrelationsView
    from lime_apt.app.detector_view import DeadTimeView, PairCorrelationView
    from lime_apt.app.field_view import FieldView
    from lime_apt.app.interface_view import InterfaceView
    from lime_apt.app.multiplicity_view import MultiplicityView
    from lime_apt.app.pme_volume_view import PmeVolumeView
    from lime_apt.app.pulse_statistics_view import PulseStatisticsView
    from lime_apt.app.saxey_view import SaxeyView
    from lime_apt.app.succession_view import SuccessionView

    QApplication.instance() or QApplication([])

    for view_cls in (
        FieldView,
        InterfaceView,
        PmeVolumeView,
        MultiplicityView,
        SaxeyView,
        CorrelationsView,
        DeadTimeView,
        PairCorrelationView,
        CoevaporationView,
        SuccessionView,
        PulseStatisticsView,
        CompositionView,
    ):
        view = view_cls()
        try:
            assert isinstance(view._explanation_label, CollapsibleExplanation), view_cls
        finally:
            _close_widget(view)


def _layout_item_widgets(item):
    """Every widget inside a layout item: the item's own widget and its descendants, or, for a
    nested layout, the same for each of its items."""
    from PySide6.QtWidgets import QWidget

    if item.widget() is not None:
        return [item.widget(), *item.widget().findChildren(QWidget)]
    if item.layout() is not None:
        layout = item.layout()
        return [w for i in range(layout.count()) for w in _layout_item_widgets(layout.itemAt(i))]
    return []


@pytest.mark.parametrize(
    "view_path",
    [
        "coevaporation_view.CoevaporationView",
        "composition_view.CompositionView",
        "correlations_view.CorrelationsView",
        "detector_view.DeadTimeView",
        "detector_view.PairCorrelationView",
        "field_view.FieldView",
        "interface_view.InterfaceView",
        "multiplicity_view.MultiplicityView",
        "pme_volume_view.PmeVolumeView",
        "pulse_statistics_view.PulseStatisticsView",
        "saxey_view.SaxeyView",
        "succession_view.SuccessionView",
    ],
)
def test_explanation_sits_below_every_control_and_display_and_directly_above_the_content(view_path):
    """In every view the info block comes after all controls, display fields (e.g. the chi2/df
    line in co-evaporation, the PMI/fragment values in composition) and messages, and directly
    before the tables/plots: in the layout that holds it, no earlier item contains a table, plot
    or 3D view, and the very next item does. Items after that content block may hold a footnote
    (co-evaporation's "combinations omitted" line), but no input control.

    A section of its own below the content (the multiplicity view's collapsible "Events split
    across pulses", issue #28) is the one exception: a widget with an explanation card of its own.
    It may have controls, and inside it the same order holds.

    The multiplicity view is also the one view whose content sits in a scroll area
    (`_ContentScroll`): with that section expanded, chart, table and section do not fit a small
    window at a readable height. The scroll area is transparent to this rule: what it holds is
    read as if it stood in the view's own layout, in its place. No other scroll area is looked
    into, so content or controls hidden in one would still fail here."""
    import importlib

    import pyqtgraph as pg
    from PySide6.QtOpenGLWidgets import QOpenGLWidget
    from PySide6.QtWidgets import (
        QAbstractButton,
        QAbstractItemView,
        QAbstractSlider,
        QAbstractSpinBox,
        QApplication,
        QComboBox,
        QScrollBar,
    )

    from lime_apt.app.multiplicity_view import _ContentScroll

    QApplication.instance() or QApplication([])

    module_name, class_name = view_path.split(".")
    view = getattr(importlib.import_module(f"lime_apt.app.{module_name}"), class_name)()
    try:
        assert bool(view.findChildren(_ContentScroll)) == (class_name == "MultiplicityView")

        content_types = (QAbstractItemView, pg.GraphicsView, QOpenGLWidget)
        input_types = (QAbstractSpinBox, QComboBox, QAbstractButton, QAbstractSlider)

        def is_internal(widget):
            # A combo box's popup list is a QAbstractItemView, a table's scroll bars are sliders:
            # parts of another widget, not controls or content in their own right.
            parent = widget.parentWidget()
            while parent is not None and parent is not view:
                if isinstance(parent, (QComboBox, QAbstractItemView, pg.GraphicsView)):
                    return True
                parent = parent.parentWidget()
            return isinstance(widget, QScrollBar)

        def contains(item, types):
            return any(
                isinstance(w, types) and not is_internal(w) for w in _layout_item_widgets(item)
            )

        def check(explanation):
            layout = explanation.parentWidget().layout()
            items = []
            for item in (layout.itemAt(i) for i in range(layout.count())):
                if isinstance(item.widget(), _ContentScroll):
                    scrolled = item.widget().widget().layout()
                    items += [scrolled.itemAt(i) for i in range(scrolled.count())]
                else:
                    items.append(item)
            index = next(i for i, item in enumerate(items) if item.widget() is explanation)
            for item in items[:index]:
                assert not contains(item, content_types), (view_path, _layout_item_widgets(item)[:3])
            assert index + 1 < len(items) and contains(items[index + 1], content_types), view_path
            sections = []
            for item in items[index + 2 :]:
                section_card = getattr(item.widget(), "_explanation_label", None)
                if section_card is not None:
                    sections.append(section_card)
                    continue
                assert not contains(item, input_types), (view_path, _layout_item_widgets(item)[:3])
            return sections

        sections = check(view._explanation_label)
        # the sections with a card of their own: the split-events section, the PME histogram (issue #152)
        assert len(sections) == (1 if class_name in ("MultiplicityView", "PmeVolumeView") else 0), view_path
        for section_card in sections:
            assert check(section_card) == []
    finally:
        _close_widget(view)


def test_main_window_dataset_list_is_narrow_and_refreshes_tooltips_when_a_dataset_is_added(tmp_path):
    """`DATASET_LIST_INITIAL_WIDTH` was narrowed from 260 to 155px (issue: left column too wide),
    which makes truncation the common case rather than the exception for a typical dataset.label()
    (name plus ion/event/species counts). `_on_dataset_loaded` must itself refresh the new item's
    tooltip, since adding an item does not fire `TruncationAwareListWidget.resizeEvent` — checked
    here by spying on `update_item_tooltips` rather than on real pixel widths, since a widget
    under layout management ignores a direct `resize()` call until the top-level window it belongs
    to is actually shown (real truncate-vs-fit behaviour is exercised at the lower level instead,
    see test_update_truncated_item_tooltips_sets_tooltip_only_when_text_does_not_fit).

    Ends by pumping events for a bit: `_on_dataset_loaded` constructs every per-dataset view and
    several of them start their own background `BusyThread` (recompute, `BoundsWorker`, ...)
    immediately via `set_dataset`. Left running, each is a queued `finished` signal this test
    never delivers — leaking into `_busy.py`'s shared count and, with it, every later test's use
    of the loading spinner (confirmed directly: without this, `_busy._count` was still 9 by the
    time a later test in this file checked it, keeping the spinner permanently "on")."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.main_window import DATASET_LIST_INITIAL_WIDTH, MainWindow
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])

    assert DATASET_LIST_INITIAL_WIDTH == 155

    epos_path = tmp_path / "a_dataset_name_long_enough_to_not_fit_the_narrow_column.epos"
    make_epos_file(epos_path, [1, 1], seed=0)
    dataset = Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=None)

    window = MainWindow()
    try:
        calls = []
        window._dataset_list.update_item_tooltips = lambda: calls.append(window._dataset_list.count())

        window._on_dataset_loaded(dataset)

        assert calls == [1]  # called once, after the new item was already added

        _pump_events(app, seconds=2.0)
    finally:
        _close_widget(window)


def test_main_window_loading_a_dataset_with_no_multi_hit_events_does_not_raise_or_block(
    tmp_path,
):
    """Root-cause regression for a real hang: `PairCorrelationView`'s background worker crashed
    on exactly this shape of dataset (two single-ion events, hence zero same-event pairs to
    correlate) with `ValueError: need at least one array to concatenate`, deep inside
    `analysis.detector._draw_control_pairs` (since replaced by the event-mixing control, issue
    #34) — `pair_correlation`'s own `n_control=len(i)` default
    was `0`, and `_draw_control_pairs`'s draw loop (`while have < n_control`, already false at
    `0 < 0`) never ran, leaving its two accumulator lists empty rather than lists of empty arrays.
    Back when `PairCorrelationView._on_failed` reported that with a blocking `QMessageBox.critical`
    (fine interactively, but in a headless/test run there is no one to dismiss it), it sat there
    for 521 seconds before this was tracked down (`saxey_view`'s "Significance" mode had the
    identical bug, via `analysis.correlation._draw_multihit_control_pairs`, since replaced as well, plus a `0 / 0`
    ZeroDivisionError right after it — both fixed alongside `_draw_control_pairs`; see
    test_detector.py's and test_correlation_significance.py's own regression tests for each fixed
    function in isolation). `_on_failed` no longer opens a blocking dialog at all (see
    `app/_error_common.py`), so this test now checks the same "did the worker actually fail"
    question through the current, non-blocking failure path — each view's own `_error_banner` —
    instead of through the no-longer-relevant absence of a `QMessageBox.critical` call. (That no
    view falls back to a dialog is checked directly by
    `test_view_on_failed_shows_banner_and_status_message_without_a_modal_dialog`.)

    This test instead exercises the whole path through the real `MainWindow`/view machinery: load
    the same degenerate dataset, let every view's worker actually finish, then switch
    `PairCorrelationView` to "Multiples vs. successive singles" and `SaxeyView` to
    "Significance" — the two modes not
    exercised by a dataset's default tab state — checking neither view's `_error_banner` becomes
    visible. Deliberately never calls `.show()` on `MainWindow`, since none of this needs a
    visible window. That is not because this bug's dialog is known to be what made `.show()`
    extremely slow on this machine mid test-suite (see git history for the now-removed clipping
    test that ran into it): this test never shows a window, so the 521-second hang above happened
    without one, and the `.show()` stall itself has not been reproduced or explained. A blocking
    dialog is only the leading hypothesis for it (see "Code conventions" in CONTRIBUTING.md), so the
    rule against showing `MainWindow` in tests stays."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.detector_view import PairCorrelationView
    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.main_window import MainWindow
    from lime_apt.app.saxey_view import SaxeyView
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])

    epos_path = tmp_path / "no_multi_hit_events.epos"
    make_epos_file(epos_path, [1, 1], seed=0)  # two single-ion events -> zero same-event pairs
    dataset = Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=None)

    window = MainWindow()
    try:
        window._on_dataset_loaded(dataset)

        _pump_events(app, seconds=1.0)

        tabs = window._view_area.widget(0)
        views_by_type = {type(tabs.widget(k)).__name__: tabs.widget(k) for k in range(tabs.count())}

        pair_view = views_by_type["PairCorrelationView"]
        assert isinstance(pair_view, PairCorrelationView)
        pair_view._mode_combo.setCurrentIndex(pair_view._mode_combo.findData("successive_singles"))
        _pump_events(app, seconds=0.5)

        saxey_view = views_by_type["SaxeyView"]
        assert isinstance(saxey_view, SaxeyView)
        saxey_view._mode_combo.setCurrentIndex(saxey_view._mode_combo.findData("significance"))
        _pump_events(app, seconds=0.5)

        # isHidden(), not isVisible(): MainWindow is deliberately never shown in
        # this test (see the docstring), and isVisible() is always False for any
        # widget whose top-level window was never shown, regardless of its own
        # setVisible() calls — isHidden() instead reflects the widget's own
        # explicit shown/hidden state (see test_error_banner_shows_message_and_
        # posts_to_status_bar_without_blocking, which checks both against a
        # shown window).
        assert pair_view._error_banner.isHidden()
        assert saxey_view._error_banner.isHidden()
    finally:
        _close_widget(window)


def test_error_banner_shows_message_and_posts_to_status_bar_without_blocking():
    """`ErrorBanner.show_error` (see `app/_error_common.py`) is what every view's `_on_failed` now
    calls instead of the old blocking `QMessageBox.critical` (see the previous test's docstring for
    the 521-second hang that motivated the change). Must not block — this call returning at all,
    synchronously, in a test with no event loop pumped afterward, is itself part of what's being
    checked — and must reach both the inline banner and, when the banner sits inside a real
    `QMainWindow`, that window's status bar. `clear` must hide the banner again without leaving
    stale text behind (relevant since a view reuses one banner across repeated failed/successful
    recomputes)."""
    from PySide6.QtWidgets import QApplication, QMainWindow

    from lime_apt.app._error_common import ErrorBanner

    QApplication.instance() or QApplication([])

    window = QMainWindow()
    banner = ErrorBanner()
    window.setCentralWidget(banner)
    window.show()

    assert not banner.isVisible()

    banner.show_error("Failed to compute mass spectrum", "boom")

    assert banner.isVisible()
    assert banner.text() == "Failed to compute mass spectrum: boom"
    assert window.statusBar().currentMessage() == "Failed to compute mass spectrum: boom"

    banner.clear()

    assert not banner.isVisible()
    assert banner.text() == ""


def test_error_banner_outside_a_main_window_shows_inline_without_raising():
    """A view constructed standalone (as most tests here do) has no `QMainWindow` to post to;
    `show_error` must still show the inline banner instead of raising on the missing status bar."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._error_common import ErrorBanner

    QApplication.instance() or QApplication([])

    banner = ErrorBanner()
    try:
        banner.show_error("Failed to compute mass spectrum", "boom")

        assert not banner.isHidden()
        assert banner.text() == "Failed to compute mass spectrum: boom"
    finally:
        _close_widget(banner)


# Every view class that owns a background worker and reports its `failed` signal through an
# `_on_failed` handler, as (module, class). `test_every_view_with_an_on_failed_handler_is_listed`
# fails if a view gains such a handler without being added here.
_VIEWS_WITH_BACKGROUND_WORKER = [
    ("lime_apt.app.mass_spectrum_view", "MassSpectrumView"),
    ("lime_apt.app.detector_view", "DeadTimeView"),
    ("lime_apt.app.detector_view", "PairCorrelationView"),
    ("lime_apt.app.multiplicity_view", "MultiplicityView"),
    ("lime_apt.app.composition_view", "CompositionView"),
    ("lime_apt.app.coevaporation_view", "CoevaporationView"),
    ("lime_apt.app.succession_view", "SuccessionView"),
    ("lime_apt.app.field_view", "FieldView"),
    ("lime_apt.app.pulse_statistics_view", "PulseStatisticsView"),
    ("lime_apt.app.saxey_view", "SaxeyView"),
    ("lime_apt.app.correlations_view", "CorrelationsView"),
    ("lime_apt.app.pme_volume_view", "PmeVolumeView"),
    ("lime_apt.app.interface_view", "InterfaceView"),
]


def _forbid_modal_dialogs(monkeypatch):
    """Make any attempt to open a modal dialog raise `AssertionError` instead of blocking.

    A modal dialog opened from a test would sit in a nested event loop with no one to dismiss it
    (see `_error_common.py` for the 521-second hang that caused), so a regression back to
    `QMessageBox` must fail the test, not stall it. Patches every way `app/` code could open one:
    the `QMessageBox` static helpers, and `exec`/`open` on `QMessageBox` and `QDialog` for
    hand-built dialogs."""
    from PySide6.QtWidgets import QDialog, QMessageBox

    def forbidden(name):
        def raise_(*args, **kwargs):
            raise AssertionError(f"a modal dialog was opened via {name}")

        return raise_

    for name in ("critical", "warning", "information", "question", "about", "aboutQt"):
        if hasattr(QMessageBox, name):
            monkeypatch.setattr(QMessageBox, name, staticmethod(forbidden(f"QMessageBox.{name}")))
    for cls in (QMessageBox, QDialog):
        for name in ("exec", "open"):
            monkeypatch.setattr(cls, name, forbidden(f"{cls.__name__}.{name}"))


def _no_dialog_is_showing() -> bool:
    from PySide6.QtWidgets import QApplication, QDialog

    return QApplication.activeModalWidget() is None and not any(
        isinstance(widget, QDialog) and widget.isVisible() for widget in QApplication.topLevelWidgets()
    )


@pytest.mark.parametrize(("module_name", "class_name"), _VIEWS_WITH_BACKGROUND_WORKER)
def test_view_on_failed_shows_banner_and_status_message_without_a_modal_dialog(
    module_name, class_name, monkeypatch
):
    """Calling a view's `_on_failed` (what its worker's `failed` signal is connected to) must show
    the failure inline in that view, post it to the status bar of the window the view sits in, and
    return without opening a dialog. Fails, rather than hangs, if the view falls back on
    `QMessageBox` (see `_forbid_modal_dialogs`).

    Checked with `isHidden()` rather than `isVisible()`: the window is deliberately never shown
    (nothing here needs it, and these include the OpenGL-backed views), and `isVisible()` is False
    for every widget under a never-shown top-level window whatever its own state."""
    import importlib

    from PySide6.QtWidgets import QApplication, QMainWindow

    QApplication.instance() or QApplication([])
    _forbid_modal_dialogs(monkeypatch)

    view = getattr(importlib.import_module(module_name), class_name)()
    window = QMainWindow()
    window.setCentralWidget(view)

    assert view._error_banner.isHidden()

    view._on_failed("boom")

    assert not view._error_banner.isHidden()
    assert view._error_banner.text().startswith("Failed to ")
    assert view._error_banner.text().endswith("boom")
    assert window.statusBar().currentMessage() == view._error_banner.text()
    assert _no_dialog_is_showing()


def test_every_view_with_an_on_failed_handler_is_listed():
    """Guards `_VIEWS_WITH_BACKGROUND_WORKER` against going stale: a new view (or a new class in an
    existing module) that defines `_on_failed` must be added there, so the test above covers it."""
    import importlib
    import inspect
    import pkgutil

    import lime_apt.app as app_package

    found = set()
    for info in pkgutil.iter_modules(app_package.__path__):
        module = importlib.import_module(f"lime_apt.app.{info.name}")
        for name, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ == module.__name__ and "_on_failed" in vars(cls):
                found.add((module.__name__, name))

    assert found == set(_VIEWS_WITH_BACKGROUND_WORKER)


def test_several_views_failing_at_once_each_show_their_own_banner_and_open_no_dialog(monkeypatch):
    """Every per-dataset view starts its own worker from `set_dataset`, so several can fail in the
    same event-loop turn. Each keeps its own banner (none is lost behind another's), the status bar
    shows the most recent failure, and nothing is queued as a dialog."""
    import importlib

    from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget

    QApplication.instance() or QApplication([])
    _forbid_modal_dialogs(monkeypatch)

    window = QMainWindow()
    tabs = QTabWidget()
    try:
        window.setCentralWidget(tabs)
        views = []
        for module_name, class_name in _VIEWS_WITH_BACKGROUND_WORKER:
            view = getattr(importlib.import_module(module_name), class_name)()
            tabs.addTab(view, class_name)
            views.append(view)

        for index, view in enumerate(views):
            view._on_failed(f"boom {index}")

        for index, view in enumerate(views):
            assert not view._error_banner.isHidden()
            assert view._error_banner.text().endswith(f"boom {index}")
        assert window.statusBar().currentMessage() == views[-1]._error_banner.text()
        assert _no_dialog_is_showing()
    finally:
        _close_widget(tabs)


def test_multiplicity_view_correction_failure_uses_its_own_banner_and_no_dialog(monkeypatch):
    """`_update_correction` is reachable from `_on_result`, i.e. from a finished background
    computation, so its `ValueError` must not open a modal dialog either. It has its own banner,
    cleared on every recomputation of the correction, so a later successful correction removes it
    without touching the other banner. A `MultiplicityWorker` failure shows in that other banner and
    removes the result (issue #137), so the correction has nothing to work on until a new result
    arrives: a control change then leaves both banners as they are."""
    import numpy as np
    from PySide6.QtWidgets import QApplication, QMainWindow

    from lime_apt.analysis.multiplicity import multiplicity_statistics
    from lime_apt.app import multiplicity_view

    QApplication.instance() or QApplication([])
    _forbid_modal_dialogs(monkeypatch)

    view = multiplicity_view.MultiplicityView()
    try:
        window = QMainWindow()
        window.setCentralWidget(view)
        view._on_result(multiplicity_statistics(np.array([2, 2, 1]), np.array([0, 0, 1])))

        real_correction = multiplicity_view.correct_multiplicity_for_efficiency

        def failing_correction(*args, **kwargs):
            raise ValueError("cannot invert")

        monkeypatch.setattr(multiplicity_view, "correct_multiplicity_for_efficiency", failing_correction)
        view._correction_checkbox.setChecked(True)

        assert not view._correction_error_banner.isHidden()
        assert view._correction_error_banner.text() == "Cannot correct multiplicity distribution: cannot invert"
        assert window.statusBar().currentMessage() == view._correction_error_banner.text()
        assert _no_dialog_is_showing()

        monkeypatch.setattr(multiplicity_view, "correct_multiplicity_for_efficiency", real_correction)
        view._n_max_spin.setValue(view._n_max_spin.value() + 1)  # any control change recomputes

        assert view._correction_error_banner.isHidden()
        assert view._error_banner.isHidden()  # the correction never shows in the worker's banner
        assert view._last_corrected is not None

        view._on_failed("worker boom")
        assert not view._error_banner.isHidden()
        assert view._error_banner.text().endswith("worker boom")
        assert view._last_result is None and view._last_corrected is None  # nothing older on display
        view._n_max_spin.setValue(view._n_max_spin.value() + 1)
        assert not view._error_banner.isHidden()  # the worker failure is untouched
        assert view._correction_error_banner.isHidden()
    finally:
        _close_widget(view)


def test_main_window_failed_loads_report_in_the_status_bar_and_open_no_dialog(tmp_path, monkeypatch):
    """A load is a background computation too: `_on_load_failed` must report through the status bar
    instead of a `QMessageBox`, so several failed loads in a row cannot pile up dialogs. Uses two
    real failing `LoadWorker`s (nonexistent files), one after the other as the disabled "Open"
    action requires, and checks the second message replaces the first, the action is enabled
    again, and no dataset was added."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    _forbid_modal_dialogs(monkeypatch)

    window = MainWindow()
    try:

        for name in ("missing_a.epos", "missing_b.epos"):
            window._start_load(tmp_path / name, None)
            window._worker.wait()
            _pump_events(app, seconds=0.3)

            assert window.statusBar().currentMessage().startswith("Failed to load dataset: ")
            assert name in window.statusBar().currentMessage()
            assert window._open_action.isEnabled()
            assert window._datasets == []
            assert _no_dialog_is_showing()
    finally:
        _close_widget(window)


def test_species_selector_view_refreshes_tooltips_when_repopulated():
    """Same truncation problem as the dataset list (narrow left column, item text routinely wider
    than the available width) applies to species names too — `_populate` must refresh tooltips
    after rebuilding the list, the same way `_on_dataset_loaded` does for the dataset list (see
    that test's docstring for why this spies on `update_item_tooltips` rather than asserting on
    real pixel widths)."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.species_selector_view import SpeciesSelectorView
    from lime_apt.io.rrng import RrngData

    QApplication.instance() or QApplication([])

    ranges = RrngData(
        species_names=["a_species_name_long_enough_to_not_fit_the_narrow_list"],
        species_colors=[None],
        species_composition=[(("Fe", 1),)],
        n_atoms=np.array([1]),
        range_lower=np.array([1.0]),
        range_upper=np.array([2.0]),
        range_species=np.array([0]),
        overlaps=[],
    )

    class _StubDatasetWithRanges:
        pass

    dataset = _StubDatasetWithRanges()
    dataset.ranges = ranges
    dataset.disabled_species = set()

    view = SpeciesSelectorView()
    try:
        calls = []
        view._list.update_item_tooltips = lambda: calls.append(view._list.count())

        view.set_dataset(dataset)

        assert calls == [1]  # called once, after the species list was already (re)built
    finally:
        _close_widget(view)


def _with_theme(theme, fn):
    """Run `fn()` under `theme`, always restoring `DARK` (the module-level default) afterward.

    `_plot_common`'s theme is process-global state (`_current_theme`), so a
    test that switches it must not leak that switch into whichever test
    runs next — every other test in this file implicitly assumes the
    default `DARK` theme is in effect when it constructs a view."""
    from lime_apt.app._plot_common import DARK, set_theme

    set_theme(theme)
    try:
        return fn()
    finally:
        set_theme(DARK)


def _pump_events(app, seconds: float) -> None:
    """Process the Qt event queue for up to `seconds`, so a real background `QThread`'s queued
    cross-thread signals (result, failure, `finished`) actually get delivered — a single
    `processEvents()` call right after `.wait()` is not enough when, as for a dataset just
    loaded, the delivered signals themselves start further `BusyThread`s (see
    `_busy.py`/`InterfaceView`'s and `PmeVolumeView`'s own `BoundsWorker`)."""
    import time

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)


def test_pulse_statistics_view_curve_uses_the_theme_accent_color():
    """Issue #19: the pulse-gap curve was `neutral_curve` gray, not the logo's accent color, unlike
    the equivalent curve in pme_volume_view.py's own PME profile. Checked in both themes — the
    comparison against the light theme's own accent runs from inside `_with_theme`'s callback,
    while `set_theme` has already fired the `on_theme_changed` signal this view's own `_apply_theme`
    is subscribed to but before `_with_theme` restores `DARK` again — since the accent color itself
    differs between themes (a lighter/darker variant of the logo green — see _plot_common.py's
    `_THEME_COLORS`), not just that *some* color changed."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._plot_common import LIGHT, theme_color
    from lime_apt.app.pulse_statistics_view import PulseStatisticsView

    QApplication.instance() or QApplication([])

    view = PulseStatisticsView()
    try:
        assert view._curve.opts["pen"].color().getRgb()[:3] == theme_color("accent")

        def check_light():
            assert view._curve.opts["pen"].color().getRgb()[:3] == theme_color("accent")

        _with_theme(LIGHT, check_light)
    finally:
        _close_widget(view)


def test_pair_correlation_view_curves_use_the_theme_colors():
    """Issue #19: same fix as the pulse statistics curve, for PairCorrelationView -- the g(r)
    markers (event-mixing mode) and the within-multiple density curve (successive-singles mode)
    use the theme accent, the successive-singles curve the neutral curve color. See the pulse
    statistics test above for why the light-theme check runs inside `_with_theme`'s callback.

    Issue #53: the two density curves are lime and violet (`curve_multiple`, `curve_successive`),
    3 px wide, the second one dashed."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._plot_common import LIGHT, theme_color
    from lime_apt.app.detector_view import PairCorrelationView

    QApplication.instance() or QApplication([])

    view = _showing(PairCorrelationView())
    try:

        def check():
            accent = theme_color("accent")
            assert view._curve.opts["symbolBrush"].color().getRgb()[:3] == accent
            multiple_pen = view._multiple_curve.opts["pen"]
            single_pen = view._single_curve.opts["pen"]
            assert multiple_pen.color().getRgb()[:3] == theme_color("curve_multiple")
            assert single_pen.color().getRgb()[:3] == theme_color("curve_successive")
            assert multiple_pen.width() == single_pen.width() == 3
            assert multiple_pen.style() == Qt.PenStyle.SolidLine
            assert single_pen.style() == Qt.PenStyle.DashLine
            # The legend text is drawn in the theme's foreground right after a switch, not only
            # once the next result relabels it.
            foreground = "#{:02x}{:02x}{:02x}".format(*theme_color("foreground")[:3])
            for _sample, label in view._legend.items:
                assert foreground in label.item.toHtml().lower()

        check()
        _with_theme(LIGHT, check)
    finally:
        _close_widget(view)


def _pair_view_dataset(tmp_path):
    """A small synthetic dataset with both single- and multi-hit events, for PairCorrelationView."""
    import numpy as np

    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    rng = np.random.default_rng(0)
    epos_path = tmp_path / "pair_view.epos"
    make_epos_file(epos_path, rng.choice([1, 1, 2, 3], size=3000).tolist(), seed=0)
    return Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=None)


def _wait_for_worker(app, view, timeout=20.0):
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if view._worker is not None and not view._worker.isRunning() and view._last_result is not None:
            app.processEvents()
            return
        time.sleep(0.01)
    raise AssertionError("pair correlation worker did not finish")


def _assert_pair_view_plot_data_finite(view):
    """Every value PairCorrelationView hands pyqtgraph -- and every value pyqtgraph derives from
    it for display, including its own log10 transform -- is finite, and error-bar lengths are
    >= 0. Non-finite values in a stepMode curve's path corrupted the C++ heap."""
    import numpy as np

    for curve in (view._curve, view._multiple_curve, view._single_curve):
        for x, y in (curve.getOriginalDataset(), curve.getData()):
            if x is None:
                continue
            assert np.all(np.isfinite(x)), curve
            assert np.all(np.isfinite(y)), curve
    opts = view._error_bars.opts
    for key in ("x", "y", "top", "bottom"):
        values = opts.get(key)
        if values is not None:
            assert np.all(np.isfinite(values)), key
    for key in ("top", "bottom"):
        values = opts.get(key)
        if values is not None:
            assert np.all(np.asarray(values) >= 0), key


def test_pair_correlation_view_log_axis_handles_error_bars_zero_and_nan():
    """g(r) is on a logarithmic y-axis by default. `PlotItem.setLogMode` does not transform an
    `ErrorBarItem` or the guide line, so the view places both in log10 coordinates itself:
    bars from log10(g - err) to log10(g + err), a bar whose lower end is <= 0 running down to
    the axis floor, the guide line at log10(1) = 0. Bins with g = 0 or NaN are left out.
    Unchecking the box goes back to linear values. The box applies to mode 2 as well, where
    empty density bins are drawn at a common floor (half the smallest positive density of both
    curves) instead of 0 or NaN. At no point does a non-finite value reach pyqtgraph."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.detector import MultiplesVsSuccessiveSingles, PairCorrelation
    from lime_apt.app.detector_view import PairCorrelationView

    QApplication.instance() or QApplication([])
    view = _showing(PairCorrelationView())
    try:
        edges = np.arange(0.0, 6.0)
        g = np.array([50.0, 4.0, 0.0, np.nan, 0.5])
        err = np.array([5.0, 0.4, 0.0, np.nan, 0.8])  # the last bar reaches below 0
        result = PairCorrelation(
            bin_edges=edges, g=g, g_err=err, real_hist=np.ones(5, int), control_hist=np.ones(5, int),
            n_events_without_partner=0, n_pairs_excluded=0,
        )
        _assert_pair_view_plot_data_finite(view)  # placeholders, before any result
        view._show_result(None, result)
        _assert_pair_view_plot_data_finite(view)

        assert view._log_checkbox.isChecked()
        assert view._plot.getPlotItem().getAxis("left").logMode
        x_shown, _ = view._curve.getOriginalDataset()
        assert list(x_shown) == [0.5, 1.5, 4.5]  # g = 0 and NaN left out
        bars = view._error_bars.opts
        kept = np.array([50.0, 4.0, 0.5])
        kept_err = np.array([5.0, 0.4, 0.8])
        assert np.allclose(bars["y"], np.log10(kept))
        assert np.allclose(bars["top"], np.log10(kept + kept_err) - np.log10(kept))
        # The axis floor is half the smallest positive value among the points (0.5) and their
        # lower bar ends (3.6, 45.0): 0.25, below every point, so no bar has a negative length.
        floor = 0.5 * 0.5
        assert np.allclose(bars["bottom"][:2], np.log10(kept[:2]) - np.log10(kept[:2] - kept_err[:2]))
        assert np.isclose(bars["bottom"][2], np.log10(0.5) - np.log10(floor))
        assert np.all(bars["bottom"] >= 0) and np.all(bars["top"] >= 0)
        assert view._guide_line.value() == 0.0

        view._log_checkbox.setChecked(False)
        _assert_pair_view_plot_data_finite(view)
        assert not view._plot.getPlotItem().getAxis("left").logMode
        assert view._guide_line.value() == 1.0
        assert np.allclose(view._error_bars.opts["y"], [50.0, 4.0, 0.0, 0.5])  # g = 0 back in

        view._log_checkbox.setChecked(True)
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("successive_singles"))
        assert not view._log_checkbox.isHidden()
        assert view._plot.getPlotItem().getAxis("left").logMode
        densities = MultiplesVsSuccessiveSingles(
            bin_edges=edges, multiple_density=np.array([0.5, 0.0, 0.3, 0.2, 0.0]),
            single_density=np.array([0.0, 0.4, 0.4, 0.2, 0.0]),
            n_multiple_pairs=10, n_single_pairs=5, max_pulse_gap=1,
        )
        _assert_pair_view_plot_data_finite(view)  # mode switched, no result yet
        view._show_result(None, densities)
        _assert_pair_view_plot_data_finite(view)
        floor = 0.5 * 0.2  # smallest positive density of either curve
        _, shown = view._multiple_curve.getOriginalDataset()
        assert np.allclose(shown, [0.5, floor, 0.3, 0.2, floor])
        _, shown = view._single_curve.getOriginalDataset()
        assert np.allclose(shown, [floor, 0.4, 0.4, 0.2, floor])
        assert np.isclose(view._plot.getViewBox().viewRange()[1][0], np.log10(floor))
        view._log_checkbox.setChecked(False)
        _assert_pair_view_plot_data_finite(view)
        _, shown = view._multiple_curve.getOriginalDataset()
        assert np.array_equal(shown, [0.5, 0.0, 0.3, 0.2, 0.0])
    finally:
        _close_widget(view)


def test_pair_correlation_view_mode_switch_changes_parameter_and_plot_and_both_modes_run(tmp_path):
    """Switching the mode relabels the one parameter field, restores that mode's own value
    (default window 100 multi-hit events, default max. pulse gap 1), swaps the plot items
    (g(r) points, error bars and guide line vs. two density curves with a legend) and the
    explanation; both modes compute on a synthetic dataset without an error."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.detector import MultiplesVsSuccessiveSingles, PairCorrelation
    from lime_apt.app.detector_view import PairCorrelationView

    app = QApplication.instance() or QApplication([])
    view = _showing(PairCorrelationView())
    try:
        view.set_dataset(_pair_view_dataset(tmp_path))
        _wait_for_worker(app, view)
        _assert_pair_view_plot_data_finite(view)

        assert view._parameter_label.text() == "Window:"
        assert view._parameter_spin.value() == 100
        assert isinstance(view._last_result, PairCorrelation)
        assert view._curve.isVisible() and view._guide_line.isVisible()
        assert not view._multiple_curve.isVisible() and not view._single_curve.isVisible()
        assert view._explanation_label._summary.startswith("Pair correlation g(r)")
        assert view._error_banner.isHidden()
        view._parameter_spin.setValue(40)  # this mode's own value, kept across switches
        _wait_for_worker(app, view)
        _assert_pair_view_plot_data_finite(view)

        view._mode_combo.setCurrentIndex(view._mode_combo.findData("successive_singles"))
        _wait_for_worker(app, view)
        _assert_pair_view_plot_data_finite(view)
        assert view._parameter_label.text() == "Maximum pulse gap N:"
        assert view._parameter_spin.value() == 1
        assert isinstance(view._last_result, MultiplesVsSuccessiveSingles)
        assert not view._curve.isVisible() and not view._guide_line.isVisible()
        assert view._multiple_curve.isVisible() and view._single_curve.isVisible()
        assert view._exclusion_label.isHidden()
        assert view._explanation_label._summary.startswith("Distances within multiple events")
        legend_texts = [label.text for _, label in view._legend.items]
        assert len(legend_texts) == 2
        assert all("pairs" in text for text in legend_texts)
        assert view._error_banner.isHidden()

        view._mode_combo.setCurrentIndex(view._mode_combo.findData("event_mixing"))
        _wait_for_worker(app, view)
        _assert_pair_view_plot_data_finite(view)
        assert view._parameter_spin.value() == 40
        assert isinstance(view._last_result, PairCorrelation)
    finally:
        # Deleted through Qt, like every other standalone view in this file, not left to
        # garbage collection at some later point: left alive, this test made the full
        # suite crash (access violation, heap corruption) in 2 of 6 runs.
        _close_widget(view)


def test_pair_correlation_view_mouse_zoom_sets_both_y_fields_to_auto_and_keeps_zoom(tmp_path):
    """Issue #25: a y field set, then a mouse zoom (rectangle, or a drag along the y axis) ->
    both y fields show "auto" again, and the zoom stays: no redraw overwrites it."""
    import numpy as np
    from PySide6.QtCore import QRectF
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.detector_view import PairCorrelationView

    app = QApplication.instance() or QApplication([])
    view = _showing(PairCorrelationView())
    try:
        view.set_dataset(_pair_view_dataset(tmp_path))
        _wait_for_worker(app, view)
        view_box = view._plot.getViewBox()

        view._y_min_spin.setValue(0.1)
        view._y_max_spin.setValue(5.0)
        assert not view._is_y_auto(view._y_min_spin) and not view._is_y_auto(view._y_max_spin)

        view_box.showAxRect(QRectF(2.0, np.log10(0.5), 5.0, np.log10(4.0) - np.log10(0.5)), padding=0)
        assert view._is_y_auto(view._y_min_spin) and view._is_y_auto(view._y_max_spin)
        (x_lo, x_hi), (y_lo, y_hi) = view_box.viewRange()
        assert np.allclose([x_lo, x_hi, y_lo, y_hi], [2.0, 7.0, np.log10(0.5), np.log10(4.0)])

        # Same through the y axis strip's own drag-zoom, which emits the signal with only y set.
        view._y_max_spin.setValue(5.0)
        view_box.setYRange(np.log10(0.7), np.log10(3.0), padding=0)
        view_box.sigRangeChangedManually.emit([False, True])
        assert view._is_y_auto(view._y_min_spin) and view._is_y_auto(view._y_max_spin)
        assert np.allclose(view_box.viewRange()[1], [np.log10(0.7), np.log10(3.0)])

        # A recompute keeps the zoom; the fields still say auto.
        view._bin_width_spin.setValue(1.5)
        _wait_for_worker(app, view)
        assert np.allclose(view_box.viewRange()[1], [np.log10(0.7), np.log10(3.0)])
        assert view._is_y_auto(view._y_min_spin) and view._is_y_auto(view._y_max_spin)
    finally:
        _close_widget(view)


def test_pair_correlation_view_zoom_survives_recompute_and_log_toggle_and_resets_on_mode_switch(tmp_path):
    """Issue #25: zooming the pair correlation plot works like the mass spectrum (rectangle
    zoom, `ZoomAxisItem` on both axes, "Reset zoom"). A zoom is kept across a recompute (bin
    width, window, N) and a log/linear switch -- y is remembered in g units, not log10 -- and a
    bound <= 0 falls back to auto on the log axis instead of raising. A mode switch resets the
    zoom and the y fields to auto."""
    import numpy as np
    from PySide6.QtCore import QRectF
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._plot_common import ZoomAxisItem
    from lime_apt.app.detector_view import PairCorrelationView

    app = QApplication.instance() or QApplication([])
    view = _showing(PairCorrelationView())
    try:
        view.set_dataset(_pair_view_dataset(tmp_path))
        _wait_for_worker(app, view)
        view_box = view._plot.getViewBox()
        assert view_box.state["mouseMode"] == view_box.RectMode
        assert isinstance(view._plot.getAxis("bottom"), ZoomAxisItem)
        assert isinstance(view._plot.getAxis("left"), ZoomAxisItem)

        def assert_x_auto():
            edges = view._last_result.bin_edges
            x_lo, x_hi = view_box.viewRange()[0]
            assert view._zoom_x is None
            assert x_lo <= edges[0] and x_hi >= edges[-1] and x_hi - x_lo < 1.1 * (edges[-1] - edges[0])

        def assert_range(x, y_log):
            (x_lo, x_hi), (y_lo, y_hi) = view_box.viewRange()
            assert np.allclose([x_lo, x_hi], x)
            assert np.allclose([y_lo, y_hi], y_log)

        # Rectangle zoom on the log axis: y in view coordinates is log10(g).
        view_box.showAxRect(QRectF(2.0, np.log10(0.5), 5.0, np.log10(4.0) - np.log10(0.5)), padding=0)
        zoom_x, zoom_y = (2.0, 7.0), (np.log10(0.5), np.log10(4.0))
        assert_range(zoom_x, zoom_y)

        # Recompute via bin width and via the window: the zoom stays.
        view._bin_width_spin.setValue(1.5)
        _wait_for_worker(app, view)
        assert_range(zoom_x, zoom_y)
        view._parameter_spin.setValue(50)
        _wait_for_worker(app, view)
        assert_range(zoom_x, zoom_y)

        # Log off and on again: the same g range, in linear and in log10 coordinates.
        view._log_checkbox.setChecked(False)
        assert_range(zoom_x, (0.5, 4.0))
        view._log_checkbox.setChecked(True)
        assert_range(zoom_x, zoom_y)

        # A zoom reaching below 0 on the linear axis: on the log axis the lower bound falls
        # back to auto (the log floor), the upper one is kept.
        view._log_checkbox.setChecked(False)
        view_box.showAxRect(QRectF(1.0, -0.5, 3.0, 3.5), padding=0)
        view._log_checkbox.setChecked(True)
        (_, _), (y_lo, y_hi) = view_box.viewRange()
        assert np.isclose(y_lo, np.log10(view._log_floor(view._last_result)))
        assert np.isclose(y_hi, np.log10(3.0))
        _assert_pair_view_plot_data_finite(view)

        # Double-clicking the x-axis resets only x.
        view._plot.getAxis("bottom")._reset_axis(view_box)
        assert_x_auto()
        assert np.isclose(view_box.viewRange()[1][1], np.log10(3.0))

        # A y field with a zoom set: the field takes y over; recompute keeps it.
        view._y_max_spin.setValue(2.0)
        _wait_for_worker(app, view)
        assert np.isclose(view_box.viewRange()[1][1], np.log10(2.0))
        view._bin_width_spin.setValue(1.0)
        _wait_for_worker(app, view)
        assert np.isclose(view_box.viewRange()[1][1], np.log10(2.0))

        # Mode switch: zoom and fields back to auto.
        view_box.showAxRect(QRectF(2.0, np.log10(0.5), 5.0, 1.0), padding=0)
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("successive_singles"))
        _wait_for_worker(app, view)
        assert view._zoom_x is None and view._zoom_y is None
        assert view._is_y_auto(view._y_min_spin) and view._is_y_auto(view._y_max_spin)
        assert_x_auto()

        # Mode 2 zoomed, log off and on with the zoom set: no error, finite data.
        view_box.showAxRect(QRectF(1.0, -2.0, 4.0, 1.5), padding=0)
        view._log_checkbox.setChecked(False)
        view._log_checkbox.setChecked(True)
        _assert_pair_view_plot_data_finite(view)
        assert view._error_banner.isHidden()

        # "Reset zoom" restores auto.
        view._reset_zoom_button.click()
        assert view._zoom_x is None and view._zoom_y is None
    finally:
        # Deleted through Qt, like every other standalone view in this file, not left to
        # garbage collection at some later point: left alive, this test made the full
        # suite crash (access violation, heap corruption) in 2 of 6 runs.
        _close_widget(view)


def test_spinner_widget_scales_the_pixmap_once_at_construction_not_per_frame():
    """`_SpinnerWidget` must scale `limette.png` exactly once, at construction, and hold onto that
    pixmap rather than rescaling the source image on every frame — checked by counting
    `QPixmap.scaled` calls across several `_advance()`/`paintEvent` cycles."""
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.main_window import _SpinnerWidget

    app = QApplication.instance() or QApplication([])

    calls = []
    original_scaled = QPixmap.scaled

    def counting_scaled(self, *args, **kwargs):
        calls.append(1)
        return original_scaled(self, *args, **kwargs)

    QPixmap.scaled = counting_scaled
    try:
        spinner = _SpinnerWidget(20)
        assert len(calls) == 1
        assert spinner._pixmap.size().width() == 20

        spinner.show()
        for _ in range(5):
            spinner._advance()
            app.processEvents()
        assert len(calls) == 1  # still just the one, construction-time scale
    finally:
        QPixmap.scaled = original_scaled


def test_spinner_widget_timer_is_parented_to_itself():
    """The rotation `QTimer` must be a child of the `_SpinnerWidget` itself, (see "Code conventions" in
    CONTRIBUTING.md): an unparented timer has no QObject whose destruction would stop it,
    so it keeps firing into an already-destroyed widget. `_SpinnerWidget` is itself a QWidget (a
    proper QObject), unlike `_gl_volume_common.GLVolumeScene`, so parenting the timer to `self`
    directly (rather than to some separate widget) is enough."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.main_window import _SpinnerWidget

    QApplication.instance() or QApplication([])

    spinner = _SpinnerWidget(20)
    try:

        assert spinner._timer.parent() is spinner
    finally:
        _close_widget(spinner)


def test_spinner_widget_timer_runs_only_while_visible():
    """The rotation timer must start when the widget becomes visible and stop the instant it is
    hidden — so nothing recomputes (or even ticks) while the loading animation isn't shown, per
    the explicit "halt the timer once hidden" requirement."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.main_window import _SpinnerWidget

    QApplication.instance() or QApplication([])

    spinner = _SpinnerWidget(20)
    try:
        assert not spinner._timer.isActive()

        spinner.show()
        assert spinner._timer.isActive()

        spinner.hide()
        assert not spinner._timer.isActive()
    finally:
        _close_widget(spinner)


def test_spinner_widget_advance_rotates_and_wraps_the_angle():
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.main_window import _SpinnerWidget

    QApplication.instance() or QApplication([])

    spinner = _SpinnerWidget(20)
    try:
        assert spinner._angle == 0.0

        n_ticks_per_turn = round(360.0 / spinner._DEGREES_PER_TICK)
        for _ in range(n_ticks_per_turn):
            spinner._advance()

        assert spinner._angle == 0.0  # exactly one full turn, wrapped back to 0
    finally:
        _close_widget(spinner)


def test_main_window_spinner_shows_while_the_load_worker_runs_and_hides_once_it_finishes(tmp_path):
    """The spinner is no longer shown/hidden by `_start_load`/`_on_load_finished` directly: it
    subscribes once to `_busy.on_busy_count_changed` (`MainWindow.__init__`), and `LoadWorker` is
    a `BusyThread` like every other worker in `app/`, so starting it is what shows the spinner —
    the same single mechanism that also covers every per-dataset view's own background
    computations (see the "several computations at once" test below).

    Waiting for the spinner to hide again needs a short polling loop, not one `processEvents()`
    call: `_on_dataset_loaded` (reached once `LoadWorker` itself finishes) constructs every
    per-dataset view, and `set_dataset` on several of them (`InterfaceView`/`PmeVolumeView`'s own
    `BoundsWorker`, plus each view's first recompute) starts its *own* `BusyThread` immediately —
    so the busy count does not actually reach zero the moment `LoadWorker` finishes, only once
    every one of those initial per-view computations has too. That cascade is the whole point of
    this change (the spinner now covers "a dataset just loaded and every view is populating
    itself", not just "the file is being read"), so the test waits for it rather than working
    around it.

    Checked with `isHidden()` (the widget's own explicit show/hide state) rather than
    `isVisible()`, which would additionally require the whole `MainWindow` to be a real, shown
    top-level window — unnecessary here and, per a prior investigation in this file, best avoided
    where it isn't needed."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])

    epos_path = tmp_path / "a.epos"
    make_epos_file(epos_path, [1, 1], seed=0)

    window = MainWindow()
    try:
        assert window._spinner.isHidden()

        window._start_load(epos_path, None)
        assert not window._spinner.isHidden()

        _pump_events(app, seconds=3.0)

        assert window._spinner.isHidden()
    finally:
        _close_widget(window)


def test_species_selector_view_checkbox_stylesheet_uses_gray_not_accent():
    """The species checkboxes were briefly accent-colored (issue #19), then reverted to plain
    native styling, and now get a themed *gray* stylesheet instead (a distinct follow-up request)
    — the checked fill/border must differ from the surrounding background in both themes (a
    `_blend` of that theme's own `background` and `foreground`, see `_apply_theme`'s docstring),
    and must not be the accent color, which stays reserved for actual highlights elsewhere."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._plot_common import LIGHT, theme_color
    from lime_apt.app.species_selector_view import SpeciesSelectorView

    QApplication.instance() or QApplication([])

    view = SpeciesSelectorView()
    try:

        def check():
            accent = theme_color("accent")
            background = theme_color("background")
            stylesheet = view._list.styleSheet()
            assert f"rgb({accent[0]}, {accent[1]}, {accent[2]})" not in stylesheet
            assert f"rgb({background[0]}, {background[1]}, {background[2]})" in stylesheet  # unchecked fill
            assert "image: url(" in stylesheet

        check()
        _with_theme(LIGHT, check)
    finally:
        _close_widget(view)


def test_species_selector_view_checkmark_image_renders_in_the_foreground_color():
    """The checkmark itself must actually render (not just be referenced by a `url()` the QSS
    parser silently ignores — confirmed directly that a `data:` URI does exactly that, which is
    why `_checkmark_image_path` writes a real temp file instead, see its docstring) and must be
    drawn in the theme's plain `foreground` ("the same color as the rest of the text"), not the
    gray used for the indicator's own fill/border."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._plot_common import theme_color
    from lime_apt.app.species_selector_view import SpeciesSelectorView
    from lime_apt.io.rrng import RrngData

    QApplication.instance() or QApplication([])

    ranges = RrngData(
        species_names=["Fe"],
        species_colors=[None],
        species_composition=[(("Fe", 1),)],
        n_atoms=np.array([1]),
        range_lower=np.array([1.0]),
        range_upper=np.array([2.0]),
        range_species=np.array([0]),
        overlaps=[],
    )

    class _StubDatasetWithRanges:
        pass

    dataset = _StubDatasetWithRanges()
    dataset.ranges = ranges
    dataset.disabled_species = set()

    view = SpeciesSelectorView()
    try:
        view.set_dataset(dataset)
        view.resize(250, 150)
        view.show()
        QApplication.processEvents()

        image = view.grab().toImage()
        foreground = theme_color("foreground")
        found = any(
            (image.pixelColor(x, y).red(), image.pixelColor(x, y).green(), image.pixelColor(x, y).blue())
            == foreground
            for x in range(image.width())
            for y in range(image.height())
        )
        assert found
    finally:
        _close_widget(view)


def test_pme_volume_view_and_interface_view_controls_do_not_force_a_wide_minimum_size():
    """Issue #16 regression.

    `PmeVolumeView`/`InterfaceView` each pack many controls into row(s) that never wrap; a plain
    `QHBoxLayout` has no way to shrink below the sum of its items' own minimum widths, so that
    sum (~1900px/~1700px) used to become the whole view's `minimumSizeHint` width. Since
    `_CurrentPageSizeMixin` (`main_window.py`) makes the tab area's minimum size track whichever
    page is current, switching to either view snapped the main window itself to that width, even
    if the user had resized it narrower. `wrap_controls_row` (`_gl_volume_common.py`) rebuilds
    each control row as a `FlowLayout` (see its own docstring), whose minimum width is just its
    single widest item rather than the sum of every item — assert that holds by checking both
    views report a minimum width nowhere near what their unwrapped controls would need.
    """
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.interface_view import InterfaceView
    from lime_apt.app.pme_volume_view import PmeVolumeView

    QApplication.instance() or QApplication([])

    for view_cls in (PmeVolumeView, InterfaceView):
        view = view_cls()
        try:
            assert view.minimumSizeHint().width() < 400
        finally:
            _close_widget(view)


def _record_control_rows(monkeypatch, module):
    """Patch `module.wrap_controls_row` so that, before the real function takes the rows apart,
    every widget in them is recorded in original row order. Embedded layouts are recorded
    recursively, so a control nested inside one would be caught missing too. Returns the list
    the rows get appended to, one list of widgets per row."""
    from lime_apt.app import _gl_volume_common, _settings_group

    recorded = []

    def collect(layout):
        widgets = []
        for i in range(layout.count()):
            item = layout.itemAt(i)
            if item.widget() is not None:
                widgets.append(item.widget())
            elif item.layout() is not None:
                widgets.extend(collect(item.layout()))
        return widgets

    def recording_wrap(*rows):
        recorded.extend(collect(row) for row in rows)
        return _gl_volume_common.wrap_controls_row(*rows)

    # The Interface and 3D PME views have their rows wrapped by the settings panel and its groups
    # (issue #113), which import `wrap_controls_row` into their own module.
    monkeypatch.setattr(_settings_group, "wrap_controls_row", recording_wrap)
    return recorded


def _showing(view):
    """Show a view built on its own for a test, so that it computes: a view computes only while it
    is shown (issue #51, `ComputeWhenShownMixin`)."""
    view.show()
    return view


def _show_event(view):
    """Send `view` a show event by hand: what it receives when its tab is shown in a window that
    the test does not show (the whole main window is not shown in tests), so that a computation waiting for the showing
    starts (issue #51, `ComputeWhenShownMixin`)."""
    from PySide6.QtGui import QShowEvent
    from PySide6.QtWidgets import QApplication

    QApplication.sendEvent(view, QShowEvent())


def _close_widget(widget):
    """Close and delete a widget a test has built -- through Qt, not left to garbage collection.

    Waits for the widget's own running worker threads first (deleting a view whose worker
    `QThread` still runs aborts the process; every worker in `app/` is parented to its view or
    window), then closes the widget and flushes only its own deferred deletion. Deliberately not
    the process-wide busy count: a count left raised elsewhere would make every cleanup wait.
    `deleteLater()` plus `processEvents()` alone would not do: outside a running event loop Qt
    does not process deferred deletes, and the widget would stay alive for the rest of the run.
    A no-op for `None` and for a widget whose C++ side is already gone.

    Views left alive by tests accumulated over the run (40 pyqtgraph ViewBoxes still
    registered after this file, half on already-deleted C++ objects) and went with a full-suite
    crash from heap corruption."""
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent, QThread
    from PySide6.QtWidgets import QApplication

    if widget is None or not shiboken6.isValid(widget):
        return
    for thread in widget.findChildren(QThread):
        if thread.isRunning():
            assert thread.wait(30_000), f"{type(thread).__name__} still running after 30 s"
    QApplication.processEvents()  # deliver the finished workers' queued signals first
    widget.close()
    widget.deleteLater()
    # This widget's deferred deletion only -- flushing every pending one in the process deletes
    # other tests' leftovers at an arbitrary point (see "Code conventions" in CONTRIBUTING.md).
    QCoreApplication.sendPostedEvents(widget, QEvent.Type.DeferredDelete)
    QApplication.processEvents()
    # What the widget's views left as cyclic garbage (pyqtgraph's parentless menus, GL items) is
    # destroyed now, in the main thread, not by a collection that happens to run in another
    # widget's worker later in the test: that hung a full run (issue #51).
    gc.collect()


def _vertical_span(widget, view):
    top = widget.mapTo(view, widget.rect().topLeft()).y()
    return top, top + widget.height()


@pytest.mark.parametrize("view_name", ["InterfaceView", "PmeVolumeView"])
def test_wrapped_control_rows_keep_every_control_visible_and_captions_with_their_controls(
    monkeypatch, view_name
):
    """Every control from every original control row must still be in the view after
    `wrap_controls_row` rebuilds the rows as `FlowLayout`s: visible, and fully inside the view's
    own rect, at every width from 700 to 1400 px. No `QScrollArea` may be left (its fixed height
    clipped the last row at 1100px once a horizontal scrollbar appeared, see `FlowLayout`).

    A caption must never wrap away from its control: for every `QLabel` in a row, the widget
    right after it in the original row, and the spin box right after any slider, must sit on the
    same line. "Same line" is checked as the label's vertical centre lying within the control's
    vertical span, so a control one line further down (at least one line height lower) fails it.

    The rows' widgets are recorded before the rebuild (see `_record_control_rows`), not listed by
    hand, so a control added later is covered automatically."""
    from PySide6.QtWidgets import (
        QAbstractSlider,
        QAbstractSpinBox,
        QApplication,
        QLabel,
        QScrollArea,
    )

    from lime_apt.app import interface_view, pme_volume_view
    from lime_apt.app._explanation_common import _BodyScroll

    QApplication.instance() or QApplication([])

    module = {"InterfaceView": interface_view, "PmeVolumeView": pme_volume_view}[view_name]
    rows = _record_control_rows(monkeypatch, module)
    view = getattr(module, view_name)()
    assert rows and all(rows)

    pairs = []
    for row in rows:
        for first, second in itertools.pairwise(row):
            if isinstance(first, QLabel) or (
                isinstance(first, QAbstractSlider) and isinstance(second, QAbstractSpinBox)
            ):
                pairs.append((first, second))
    assert pairs

    # The 3D PME view hides the color fields of the image it does not show (3D or 2D map, issue
    # #76): those must be hidden, every other control visible, in either display.
    # The interface view hides the controls of the mode it is not in (plane or isosurface, issue #109).
    displays = ["3d", "2d"] if view_name == "PmeVolumeView" else ["plane", "isosurface"]
    try:
        for group in view.settings_groups():  # closed by default (#113); the controls of a closed group are hidden
            group.set_expanded(True, remember=False)
        view.show()
        # (the explanation band's own scroll area is not the controls': it scrolls the text)
        assert not [a for a in view.findChildren(QScrollArea) if not isinstance(a, _BodyScroll)]
        for display in displays:
            if view_name == "PmeVolumeView":
                view._display_combo.setCurrentIndex(view._display_combo.findData(display))
                hidden = view.display_hidden_controls()
            else:
                view._mode_combo.setCurrentIndex(view._mode_combo.findData(display))
                hidden = view.mode_hidden_controls()
            assert hidden
            for width in (700, 800, 900, 1000, 1100, 1200, 1300, 1400):
                view.resize(width, 900)
                QApplication.processEvents()
                own_rect = view.rect()
                for row in rows:
                    for control in row:
                        if any(control is h for h in hidden):
                            assert not control.isVisible(), (display, control)
                            continue
                        assert control.isVisible(), (display, width, control)
                        top_left = control.mapTo(view, control.rect().topLeft())
                        bottom_right = control.mapTo(view, control.rect().bottomRight())
                        assert own_rect.contains(top_left), (width, control)
                        assert own_rect.contains(bottom_right), (width, control)
                for label, control in pairs:
                    if any(label is h for h in hidden):
                        continue
                    label_top, label_bottom = _vertical_span(label, view)
                    control_top, control_bottom = _vertical_span(control, view)
                    centre = (label_top + label_bottom) / 2
                    assert control_top <= centre <= control_bottom, (
                        width,
                        label.text() if isinstance(label, QLabel) else label,
                        control,
                    )
    finally:
        _close_widget(view)


def test_wrap_controls_row_keeps_embedded_layouts_whole():
    """An embedded layout in a control row (`row.addLayout(...)`) must survive
    `wrap_controls_row` with all its widgets, still together in their own layout, and the
    trailing stretch must be dropped rather than turning into anything visible."""
    from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QSpinBox

    from lime_apt.app._gl_volume_common import wrap_controls_row

    QApplication.instance() or QApplication([])

    caption, spin = QLabel("Value:"), QSpinBox()
    inner_a, inner_b = QSpinBox(), QSpinBox()
    inner = QHBoxLayout()
    inner.addWidget(inner_a)
    inner.addWidget(inner_b)
    row = QHBoxLayout()
    row.addWidget(caption)
    row.addWidget(spin)
    row.addLayout(inner)
    row.addStretch()

    container = wrap_controls_row(row)
    try:
        for widget in (caption, spin, inner_a, inner_b):
            assert container.isAncestorOf(widget), widget
        assert inner_a.parentWidget() is inner_b.parentWidget()
        assert inner_a.parentWidget().layout() is inner
        assert caption.parentWidget() is spin.parentWidget()
    finally:
        _close_widget(container)


class _StubDataset:
    """Minimal stand-in for load_worker.Dataset — just enough for SpeciesSelectorView.set_dataset
    and status-bar formatting, so _remove_dataset's own bookkeeping can be tested without loading
    a real .epos file through every per-dataset view."""

    def __init__(self, name):
        self.name = name
        self.ranges = None
        self.disabled_species = set()


def _populate_stub_dataset(window, name):
    """Append one _StubDataset to window's four parallel structures, the way _on_dataset_loaded
    does for a real one — a bare QTabWidget/QWidget stand in for the per-dataset tabs/views,
    since this exercises _remove_dataset's index bookkeeping, not any actual view."""
    from PySide6.QtWidgets import QListWidgetItem, QTabWidget, QWidget

    dataset = _StubDataset(name)
    window._datasets.append(dataset)
    window._dataset_list.addItem(QListWidgetItem(name))
    window._species_aware_views.append((QWidget(),))
    window._view_area.addWidget(QTabWidget())
    return dataset


def test_remove_dataset_keeps_the_parallel_lists_aligned_and_resyncs_the_current_selection():
    """_remove_dataset must remove the same index from _view_area, _datasets and
    _species_aware_views together (they are kept aligned by index — see main_window.py's module
    docstring), and leave the dataset list's current selection, _view_area's displayed page and
    the species selector all pointing at the same, correct dataset afterwards — whether the
    removed row was the selected one or not, and clearing the species selector once none are
    left."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.main_window import MainWindow

    QApplication.instance() or QApplication([])

    window = MainWindow()
    try:
        a = _populate_stub_dataset(window, "a")
        _populate_stub_dataset(window, "b")
        c = _populate_stub_dataset(window, "c")

        # Removing a row that is *not* the current selection must leave the
        # selection (by dataset identity) untouched.
        window._dataset_list.setCurrentRow(2)  # "c"
        window._remove_dataset(1)  # "b"

        assert window._datasets == [a, c]
        assert len(window._species_aware_views) == 2
        assert window._view_area.count() == 2
        assert window._dataset_list.count() == 2
        assert window._view_area.currentIndex() == window._dataset_list.currentRow() == 1
        assert window._species_selector_view._dataset is c

        # Removing the *currently selected* row must move the selection to
        # whatever QListWidget itself now considers current, and resync
        # everything else to that — QListWidget.currentRowChanged reports an
        # unreliable row number for exactly this case (confirmed directly:
        # removing the current row out of more than two reports the new
        # current item's row from *before* the removal), so this is the
        # regression that matters most here.
        window._remove_dataset(window._dataset_list.currentRow())  # "c"

        assert window._datasets == [a]
        assert window._dataset_list.currentRow() == 0
        assert window._species_selector_view._dataset is a

        # Removing the last dataset must clear the species selector rather
        # than leave it showing the just-removed dataset's species.
        window._remove_dataset(window._dataset_list.currentRow())  # "a"

        assert window._datasets == []
        assert window._view_area.count() == 0
        assert window._dataset_list.count() == 0
        assert window._species_selector_view._dataset is None
    finally:
        _close_widget(window)


def test_main_window_spinner_hides_only_once_every_concurrent_busy_thread_has_finished():
    """`_busy.py`'s count is a genuine count, not a boolean: with several `BusyThread`s running at
    once (several views computing in the background simultaneously, exactly as the shared
    mechanism this module introduces is meant to cover), the spinner must stay visible as long as
    *any* of them is still going, and disappear only once the *last* one finishes — not the first.
    Uses two workers with deliberately different durations so the short one's finish, well before
    the long one's, is a real intermediate check rather than a coincidence of timing."""
    import time

    from PySide6.QtWidgets import QApplication

    from lime_apt.app._busy import BusyThread
    from lime_apt.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])

    class _TimedWorker(BusyThread):
        def __init__(self, duration: float) -> None:
            super().__init__()
            self._duration = duration

        def run(self) -> None:
            time.sleep(self._duration)

    window = MainWindow()
    try:
        assert window._spinner.isHidden()

        short_worker = _TimedWorker(0.1)
        long_worker = _TimedWorker(1.0)
        short_worker.start()
        long_worker.start()
        app.processEvents()
        assert not window._spinner.isHidden()  # two running at once

        short_worker.wait()
        _pump_events(app, seconds=0.3)
        assert long_worker.isRunning()
        assert not window._spinner.isHidden()  # one finished, the other is not — must stay visible

        long_worker.wait()
        _pump_events(app, seconds=0.3)
        assert not long_worker.isRunning()
        assert window._spinner.isHidden()  # only now, with both finished, does it disappear
    finally:
        _close_widget(window)


def test_stop_dataset_workers_waits_for_a_running_thread_and_blocks_its_signals():
    """_remove_dataset relies on _stop_dataset_workers to guarantee a per-dataset view's
    `BusyThread` worker has actually finished — and can no longer deliver a signal — before the
    view (and the thread object itself) gets deleted: none of these workers support cooperative
    cancellation (they run one bounded numpy computation start to finish), and Qt aborts if a
    running QThread is destroyed instead of waited for.

    Also the "view removed while it is still computing" half of the busy-count correctness this
    module's docstring/`_busy.py` asks for: `blockSignals(True)` right after this would otherwise
    silently swallow the `finished` signal `BusyThread` relies on to decrement the shared busy
    count, permanently leaking one — `_stop_dataset_workers` must call `force_finish()` on a
    still-running `BusyThread` *before* blocking it to avoid exactly that, checked here via the
    module-level count directly."""
    import time

    from PySide6.QtWidgets import QApplication, QTabWidget, QWidget

    from lime_apt.app import _busy
    from lime_apt.app._busy import BusyThread
    from lime_apt.app.main_window import MainWindow

    QApplication.instance() or QApplication([])

    class _SlowWorker(BusyThread):
        def run(self) -> None:
            time.sleep(0.2)

    class _DummyView(QWidget):
        def __init__(self):
            super().__init__()
            self._worker = _SlowWorker()
            self._worker.start()

    window = MainWindow()
    view = None
    tabs = None
    try:
        view = _DummyView()
        tabs = QTabWidget()
        tabs.addTab(view, "Dummy")
        assert view._worker.isRunning()
        assert _busy._count >= 1

        count_before = _busy._count
        window._stop_dataset_workers(tabs)

        assert not view._worker.isRunning()
        assert view._worker.signalsBlocked()
        assert _busy._count == count_before - 1
    finally:
        _close_widget(tabs)
        _close_widget(view)
        _close_widget(window)


def test_gl_volume_scene_timer_is_parented_to_its_gl_view_and_stoppable():
    """GLVolumeScene's axis-label/scale-bar reprojection QTimer must be a child of the
    GLViewWidget it reprojects onto, so it is destroyed together with it: GLVolumeScene itself is
    a plain Python object, not a QObject, so Qt has no receiver whose destruction would otherwise
    auto-disconnect (or auto-stop) this timer — unlike, say, a QTimer.singleShot bound to a
    QWidget's own method. `stop()` must also end it immediately on its own, independent of that
    parenting (see main_window.py's _stop_dataset_timers, which calls it during dataset removal)."""
    import pyqtgraph.opengl as gl
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._gl_volume_common import GLVolumeScene

    QApplication.instance() or QApplication([])

    gl_view = gl.GLViewWidget()
    try:
        scene = GLVolumeScene(gl_view)

        assert scene._timer.parent() is gl_view
        gl_view.show()  # the timer runs only while its view is shown
        QApplication.processEvents()
        assert scene._timer.isActive()

        scene.stop()

        assert not scene._timer.isActive()
    finally:
        _close_widget(gl_view)


@pytest.mark.parametrize("size", [(0, 300), (400, 0), (0, 0)])
def test_gl_volume_scene_survives_a_gl_view_with_zero_width_or_height(size):
    """Regression: with the 3D view's width or height at 0 (splitter dragged shut, window
    minimized, tab being built or torn down), the axis-label reprojection timer raised
    `ZeroDivisionError` in `OrthographicGLViewWidget.projectionMatrix` (`t = r * h / w`), via
    `_update_axis_label_positions` -> `project_to_widget`. The scale bar went through the same
    path. Every update must now be a no-op on an empty view, and the projection itself must
    never divide by a width or height <= 0."""
    import math

    import pyqtgraph.opengl as gl
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._gl_volume_common import (
        GLVolumeScene,
        OrthographicGLViewWidget,
        project_to_widget,
    )

    QApplication.instance() or QApplication([])

    for view_cls in (OrthographicGLViewWidget, gl.GLViewWidget):
        gl_view = view_cls()
        try:
            gl_view.resize(*size)
            assert (gl_view.width(), gl_view.height()) == size
            scene = GLVolumeScene(gl_view)
            scene.reset_camera((0.0, 10.0, 0.0, 10.0, 0.0, 30.0))  # reprojects the axis labels
            scene._update_axis_label_positions()
            scene.set_show_axes(False)  # so the scale bar's update runs past its early return
            scene.update_scale_bar()
            assert project_to_widget(gl_view, (1.0, 2.0, 3.0)) is None
            if isinstance(gl_view, OrthographicGLViewWidget):
                matrix = gl_view.projectionMatrix((0, 0, *size), (0, 0, *size))
                assert all(math.isfinite(v) for v in matrix.data())
            scene.stop()
        finally:
            _close_widget(gl_view)


def test_gl_volume_scene_update_methods_are_no_ops_once_the_gl_view_is_destroyed():
    """Regression test for a crash on dataset removal: GLVolumeScene's reprojection timer used to
    be unparented and kept ticking after the dataset's GLViewWidget (and its axis-label/scale-bar
    overlay children) were destroyed, reaching into an already-deleted C++ object on the next tick
    ("Internal C++ object ... already deleted"). `shiboken6.delete` destroys gl_view (and, being
    its children, the overlay labels and the timer itself) immediately rather than waiting on
    deleteLater()'s deferred timing, reproducing exactly the state a late tick used to see; both
    methods the timer calls each tick must now be no-ops instead of raising."""
    import pyqtgraph.opengl as gl
    import shiboken6
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._gl_volume_common import GLVolumeScene

    QApplication.instance() or QApplication([])

    gl_view = gl.GLViewWidget()
    try:
        scene = GLVolumeScene(gl_view)
        scene.reset_camera((0.0, 1.0, 0.0, 1.0, 0.0, 1.0))
        scene.set_show_axes(False)  # so update_scale_bar's body runs past its early return

        shiboken6.delete(gl_view)

        scene._update_axis_label_positions()
        scene.update_scale_bar()
    finally:
        _close_widget(gl_view)


def test_gl_volume_scene_axis_labels_stay_hidden_until_the_camera_has_bounds():
    """Regression: with no dataset loaded, the x/y/z axis labels were visible at the GL view's
    (0, 0), all three on top of each other, reading as one garbled "g (nm)" in the top-left
    corner of both 3D views. They must stay hidden until `reset_camera` has given them a
    position, then show at three distinct positions, and still follow "Show axes"."""
    import pyqtgraph.opengl as gl
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._gl_volume_common import GLVolumeScene

    QApplication.instance() or QApplication([])

    gl_view = gl.GLViewWidget()
    gl_view.resize(600, 500)
    scene = GLVolumeScene(gl_view)
    labels = (scene.x_label, scene.y_label, scene.z_label)
    try:
        gl_view.show()
        QApplication.processEvents()
        assert not any(label.isVisible() for label in labels)

        scene.set_show_axes(False)
        scene.set_show_axes(True)
        assert not any(label.isVisible() for label in labels)

        scene.reset_camera((0.0, 10.0, 0.0, 10.0, 0.0, 10.0))
        QApplication.processEvents()
        assert all(label.isVisible() for label in labels)
        assert len({label.pos().toTuple() for label in labels}) == 3

        scene.set_show_axes(False)
        assert not any(label.isVisible() for label in labels)
        scene.set_show_axes(True)
        assert all(label.isVisible() for label in labels)
    finally:
        scene.stop()
        _close_widget(gl_view)


def _saxey_view_with_pending_square_check():
    """A shown SaxeyView whose `SquarePlotWidget` has its deferred `_square_view_box` re-check
    queued right now (its `_square_timer` running), so a test can show the call really was
    pending, rather than passing because nothing was queued. Returns (view, plot)."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app import _plot_common, saxey_view

    app = QApplication.instance() or QApplication([])
    view = saxey_view.SaxeyView()
    view.resize(900, 700)
    view.show()
    for _ in range(20):
        app.processEvents()
    plot = view.findChildren(_plot_common.SquarePlotWidget)[0]
    plot.setFixedWidth(plot.width() + 200)  # far from square: the next check wants to fix it
    plot.resize(plot.width(), plot.height() - 40)  # synchronous resizeEvent queues the re-check
    return view, plot


def test_saxey_square_check_is_dropped_when_the_view_is_deleted_before_it_runs(monkeypatch, capfd):
    """Regression: `_square_view_box` queued its follow-up check as a bare bound method,
    `QTimer.singleShot(0, self._square_view_box)`. Deleting the view before that check ran
    left PySide holding the method's Python wrapper, so the check still ran on the deleted
    widget and failed with "Internal C++ object (ViewBox) already deleted". With the view as
    explicit receiver Qt drops the call. The view is deleted immediately here (deferred
    deletion processed at once), before the queued check gets a chance to run -- the order
    that produced the traceback."""
    import sys

    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    view, plot = _saxey_view_with_pending_square_check()
    assert plot._square_timer.isActive(), "no deferred check was queued, so this test would prove nothing"

    hook_calls = []
    monkeypatch.setattr(sys, "excepthook", lambda *args: hook_calls.append(args))
    capfd.readouterr()
    view.deleteLater()
    # Only this view's own deferred deletion, not every one pending in the process: flushing
    # all of them deleted leftovers of earlier tests at an arbitrary point too.
    QCoreApplication.sendPostedEvents(view, QEvent.Type.DeferredDelete)
    del view, plot
    for _ in range(20):
        app.processEvents()

    err = capfd.readouterr().err
    assert "already deleted" not in err
    assert "Traceback" not in err
    assert hook_calls == []


def test_a_saxey_view_deleted_before_its_square_check_ran_leaves_nothing_behind():
    """Issue #42: the deferred re-check used to be `QTimer.singleShot(0, self,
    self._square_view_box)`. With the view deleted before it ran, Qt dropped the call, but PySide
    kept the bound method -- and with it the plot's Python wrapper, its PlotItem, ViewBoxes and
    22 parentless context menus, for good. The check now runs on a timer owned by the widget:
    after the deletion and a garbage collection nothing of the plot is left."""
    import gc

    import pyqtgraph as pg
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication, QMenu

    from lime_apt.app._plot_common import SquarePlotWidget

    app = QApplication.instance() or QApplication([])

    def alive():
        gc.collect()
        objects = gc.get_objects()
        return (
            sum(isinstance(o, SquarePlotWidget) for o in objects),
            sum(isinstance(o, pg.ViewBox) for o in objects),
            sum(1 for w in QApplication.topLevelWidgets() if shiboken6.isValid(w) and isinstance(w, QMenu)),
        )

    before = alive()
    view, plot = _saxey_view_with_pending_square_check()
    pending = getattr(plot, "_square_timer", None)
    pending = pending is not None and pending.isActive()
    view.close()
    view.deleteLater()
    QCoreApplication.sendPostedEvents(view, QEvent.Type.DeferredDelete)  # before the check runs
    del view, plot
    for _ in range(20):
        app.processEvents()
    plots, view_boxes, menus = (a - b for a, b in zip(alive(), before))
    assert (plots, view_boxes, menus) == (0, 0, 0), (plots, view_boxes, menus)
    assert pending  # the check was really queued when the view went


def test_the_stale_hint_bar_does_not_outlive_its_window():
    """Issue #42: the notice in the status bar subscribed to theme changes with a lambda holding
    itself, which the module-level theme notifier kept for good -- the bar's Python wrapper
    outlived its window. A bound method lets Qt drop the connection with the widget."""
    import gc

    from PySide6.QtWidgets import QApplication

    from lime_apt.app._stale_hint import StaleHintBar
    from lime_apt.app.main_window import MainWindow

    QApplication.instance() or QApplication([])

    def bars():
        gc.collect()
        return sum(isinstance(o, StaleHintBar) for o in gc.get_objects())

    before = bars()
    window = MainWindow()
    _close_widget(window)
    del window
    assert bars() == before


def test_saxey_square_check_still_squares_the_view_box_of_a_live_view():
    """The deferred re-check must still run for a view that stays alive: after the event loop
    has run, the ViewBox (the drawing area, not the whole plot widget) is square."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    view, plot = _saxey_view_with_pending_square_check()
    assert plot._square_timer.isActive()
    try:
        for _ in range(40):
            app.processEvents()
        box = plot.getPlotItem().getViewBox().geometry()
        assert abs(box.width() - box.height()) <= 2, (box.width(), box.height())
    finally:
        # Not deleteLater() + processEvents(): outside a running event loop that deletes
        # nothing and leaves the view alive for the rest of the run.
        _close_widget(view)


def test_stop_dataset_timers_stops_a_gl_volume_scenes_reprojection_timer():
    """Mirrors test_stop_dataset_workers_waits_for_a_running_thread_and_blocks_its_signals for
    _stop_dataset_timers, main_window.py's analogous step for GLVolumeScene's QTimer (see
    _remove_dataset, which calls both alongside each other before a dataset's views are
    discarded)."""
    import pyqtgraph.opengl as gl
    from PySide6.QtWidgets import QApplication, QTabWidget, QWidget

    from lime_apt.app._gl_volume_common import GLVolumeScene
    from lime_apt.app.main_window import MainWindow

    QApplication.instance() or QApplication([])

    class _DummyView(QWidget):
        def __init__(self):
            super().__init__()
            self._gl_view = gl.GLViewWidget(self)  # in the view, so it is shown with its tab
            self._scene = GLVolumeScene(self._gl_view)

    window = MainWindow()
    view = None
    tabs = None
    try:
        view = _DummyView()
        tabs = QTabWidget()
        tabs.addTab(view, "Dummy")
        tabs.show()  # the timer runs only while its view is shown
        QApplication.processEvents()
        assert view._scene._timer.isActive()

        window._stop_dataset_timers(tabs)

        assert not view._scene._timer.isActive()
    finally:
        _close_widget(tabs)
        _close_widget(view)
        _close_widget(window)


def test_gl_volume_scene_timer_runs_only_while_its_view_is_shown():
    """The axis-label/scale-bar reprojection timer has nothing to do while its 3D view is hidden
    -- a closed view, a tab not shown -- and used to keep running from construction until the
    widget was deleted: a closed view kept ticking (issue #42, leftover timers between tests). It
    starts when the view is shown and stops when it is hidden; `stop()` stops it for good."""
    import pyqtgraph.opengl as gl
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._gl_volume_common import GLVolumeScene

    QApplication.instance() or QApplication([])
    gl_view = gl.GLViewWidget()
    gl_view.resize(300, 200)
    scene = GLVolumeScene(gl_view)
    try:
        assert not scene._timer.isActive()  # not shown yet
        gl_view.show()
        QApplication.processEvents()
        assert scene._timer.isActive()
        gl_view.hide()
        assert not scene._timer.isActive()
        gl_view.show()
        QApplication.processEvents()
        assert scene._timer.isActive()
        gl_view.close()
        assert not scene._timer.isActive()
        scene.stop()
        gl_view.show()
        QApplication.processEvents()
        assert not scene._timer.isActive()  # stopped for good
    finally:
        scene.stop()
        _close_widget(gl_view)


def test_main_window_spinner_and_stale_hint_never_remain_as_parentless_windows():
    """The loading spinner and the stale-result notice live in the status bar only while needed.
    They were created without a parent, so one that was never added (or the window closed while
    it was out of the bar) outlived the window as a parentless top-level widget (issue #42,
    leftovers between tests). They belong to the window from the start and go with it."""
    import shiboken6
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.main_window import MainWindow

    QApplication.instance() or QApplication([])
    window = MainWindow()
    spinner, bar = window._spinner, window._stale_bar
    try:
        for widget in (spinner, bar):
            assert widget.parent() is not None and not widget.isWindow()
        window._on_busy_count_changed(1)  # into the status bar ...
        window._on_busy_count_changed(0)  # ... and out again
        assert spinner.parent() is not None and not spinner.isWindow() and spinner.isHidden()
        assert bar.isHidden()
    finally:
        _close_widget(window)
    assert not shiboken6.isValid(spinner) and not shiboken6.isValid(bar)
    assert not any(w is spinner or w is bar for w in QApplication.topLevelWidgets())


def test_closing_a_dataset_destroys_its_plot_menus_in_the_main_thread_not_in_a_worker(tmp_path):
    """Issue #42: the views of a closed dataset leave pyqtgraph's parentless context menus behind
    as cyclic garbage, which only the garbage collector frees -- in whichever thread happens to
    trigger the next collection. A worker allocating Python objects while the main thread waits
    used to be that thread, and a Qt widget destroyed outside the GUI thread is undefined
    behavior. `_remove_dataset` now collects in the main thread right after the deletion.

    Set up so that the worker would collect first: automatic collection is off until the worker
    starts, then its thresholds are low and the main thread blocks in `join()`; the worker is
    started from the event loop just after the app's own deferred step (connected later to the
    same `destroyed` signal). Every menu reports the thread its C++ object is destroyed in."""
    import gc
    import threading

    import shiboken6
    from PySide6.QtCore import QEventLoop, Qt, QThread, QTimer
    from PySide6.QtWidgets import QApplication, QMenu

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.main_window import MainWindow
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])

    def menu_ptrs():
        return {
            shiboken6.getCppPointer(w)[0]
            for w in QApplication.topLevelWidgets()
            if shiboken6.isValid(w) and isinstance(w, QMenu)
        }

    epos_path = tmp_path / "closing.epos"
    make_epos_file(epos_path, [1, 2, 3] * 300, seed=0)
    window = MainWindow()
    main_thread = threading.get_ident()
    destroyed_in = []  # True: main thread
    thresholds = gc.get_threshold()
    deadline = QTimer()  # a timer of the test's own, stopped below: not a queued singleShot
    deadline.setSingleShot(True)
    try:
        before = menu_ptrs()
        window._on_dataset_loaded(Dataset(name="closing", epos=read_epos(epos_path), ranges=None))
        _pump_events(app, seconds=2.0)  # the views' first computations
        tabs = window._view_area.widget(0)
        for thread in tabs.findChildren(QThread):
            thread.wait()
        app.processEvents()
        dataset_menus = [
            w for w in QApplication.topLevelWidgets()
            if shiboken6.isValid(w) and isinstance(w, QMenu) and shiboken6.getCppPointer(w)[0] not in before
        ]
        assert len(dataset_menus) > 50
        for menu in dataset_menus:
            menu.destroyed.connect(
                lambda *_: destroyed_in.append(threading.get_ident() == main_thread),
                Qt.ConnectionType.DirectConnection,
            )
        n_menus = len(dataset_menus)
        del dataset_menus, menu

        gc.collect()
        gc.disable()  # nothing collects until the worker runs
        done = threading.Event()

        def allocate():
            junk = []
            while not done.wait(0) and len(destroyed_in) < n_menus:
                junk.append([{"k": k} for k in range(100)])
                if len(junk) > 100:
                    junk.clear()

        def start_worker(*_args):
            def run():
                gc.set_threshold(10, 2, 2)
                gc.enable()
                allocate()

            worker = threading.Thread(target=run)
            worker.start()
            worker.join(timeout=10)  # the main thread waits without allocating
            done.set()
            loop.quit()

        loop = QEventLoop()
        window._remove_dataset(0)
        tabs.destroyed.connect(lambda *_: QTimer.singleShot(0, start_worker))  # after the app's own step
        deadline.timeout.connect(loop.quit)
        deadline.start(30_000)
        loop.exec()
        deadline.stop()
        gc.enable()
        gc.set_threshold(*thresholds)
        gc.collect()
        assert len(destroyed_in) == n_menus, (len(destroyed_in), n_menus)
        assert destroyed_in.count(False) == 0, f"{destroyed_in.count(False)} of {n_menus} menus destroyed in the worker"
    finally:
        deadline.stop()
        gc.enable()
        gc.set_threshold(*thresholds)
        _close_widget(window)


def test_close_widget_leaves_no_qt_object_for_a_worker_thread_to_collect(tmp_path):
    """Issue #51: a full run hung for over 20 minutes. A test closed one `MainWindow` and loaded
    a dataset into a second; the first window's views had left Qt objects as cyclic garbage (431
    of them, pyqtgraph's parentless menus and the 3D views' GL items among them), and an
    automatic collection that happened to run in a worker of the second window destroyed them
    there. The worker then held the GIL in the collection while waiting for the main thread,
    which waited for the GIL (faulthandler: both threads at a function's first line, where
    CPython collects and hands over the GIL). Forced in a script (a collection in a thread while
    the second window loads), 2 of 10 runs hung and every run destroyed 36 menus in that thread;
    with this fix 0 of 10 and none. `_close_widget` now collects in the main thread, as
    `MainWindow._remove_dataset` does in the app, so no Qt object of the closed widget is left
    for any other thread."""
    import gc
    import time

    import shiboken6
    from PySide6.QtCore import QObject
    from PySide6.QtWidgets import QApplication

    from lime_apt.app import _busy
    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.main_window import MainWindow
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])
    epos_path = tmp_path / "closed.epos"
    make_epos_file(epos_path, [1, 2, 1, 3], seed=0)
    window = MainWindow()
    try:
        window._on_dataset_loaded(Dataset(name="closed", epos=read_epos(epos_path), ranges=None))
        deadline = time.monotonic() + 30
        while _busy._count > 0 and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
    finally:
        _close_widget(window)

    # `window` is still bound, as `reference` was in the test that hung: what its graph holds is
    # reachable and stays so until the test ends, where conftest.py collects in the main thread.
    gc.disable()
    try:
        gc.set_debug(gc.DEBUG_SAVEALL)  # keep what a collection would free, to look at it
        gc.collect()
        gc.set_debug(0)
        live = [o for o in gc.garbage if isinstance(o, QObject) and shiboken6.isValid(o)]
        found = f"{len(live)} live Qt objects, e.g. {sorted({type(o).__name__ for o in live})[:8]}"
        del live
        gc.garbage.clear()
    finally:
        gc.set_debug(0)
        gc.enable()
        gc.collect()  # whatever was kept goes now, in the main thread
    assert found.startswith("0 "), found


def test_closing_the_window_stops_every_datasets_workers_and_timers(tmp_path, monkeypatch):
    """Closing the window ends the process, and the views go with the interpreter, when no event
    loop runs any more. A worker still computing then could be the thread that collects their
    garbage, as when a dataset is closed (issue #42), and a QThread destroyed while running aborts
    the process. Closing stops every dataset's workers and timers first, as closing one dataset
    does."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.main_window import MainWindow
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])
    epos_path = tmp_path / "close_window.epos"
    make_epos_file(epos_path, [1, 2, 3] * 100, seed=0)
    window = MainWindow()
    try:
        for name in ("a", "b"):
            window._on_dataset_loaded(Dataset(name=name, epos=read_epos(epos_path), ranges=None))
        _pump_events(app, seconds=1.0)
        stopped_workers, stopped_timers = [], []
        monkeypatch.setattr(window, "_stop_dataset_workers", lambda tabs: stopped_workers.append(tabs))
        monkeypatch.setattr(window, "_stop_dataset_timers", lambda tabs: stopped_timers.append(tabs))
        window.close()
        expected = [window._view_area.widget(i) for i in range(window._view_area.count())]
        assert stopped_workers == expected and stopped_timers == expected and len(expected) == 2
    finally:
        monkeypatch.undo()
        _close_widget(window)


def test_orthographic_gl_view_widget_projection_matrix_has_no_perspective_divide():
    """`OrthographicGLViewWidget.projectionMatrix` must build a true orthographic box, not a
    frustum: a perspective projection's bottom row is `(0, 0, -1, 0)` (it divides by -z), while an
    orthographic one's is `(0, 0, 0, 1)` (no division at all). This is the one property that
    distinguishes the two families of projection matrix outright, independent of any specific
    field-of-view or distance value."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._gl_volume_common import OrthographicGLViewWidget

    QApplication.instance() or QApplication([])

    view = OrthographicGLViewWidget()
    try:
        view.resize(400, 300)
        view.setCameraPosition(distance=20.0, elevation=30, azimuth=45)
        viewport = view.getViewport()

        matrix = np.array(view.projectionMatrix(viewport, viewport).data()).reshape(4, 4).T

        assert np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0])
    finally:
        _close_widget(view)


def test_orthographic_gl_view_widget_half_width_at_pivot_matches_perspective_frustum():
    """The half-width of the orthographic box at the camera's pivot (`opts['center']`,
    `opts['distance']` away) must equal `distance * tan(fov/2)` — the cross-section a perspective
    frustum with the same `distance`/`fov` would have at that same depth (see the class docstring).
    That correspondence, not a specific matrix layout, is what keeps `distance` and `fov` behaving
    as zoom controls for an orthographic camera exactly as they did for the perspective one."""
    import math

    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._gl_volume_common import OrthographicGLViewWidget

    QApplication.instance() or QApplication([])

    view = OrthographicGLViewWidget()
    try:
        view.resize(400, 400)  # square, so width and height agree and only x needs checking
        view.setCameraPosition(distance=20.0, elevation=0, azimuth=0)
        viewport = view.getViewport()

        matrix = np.array(view.projectionMatrix(viewport, viewport).data()).reshape(4, 4).T
        half_width = 1.0 / matrix[0, 0]  # ortho() maps +-half_width to +-1, i.e. scales x by 1/half_width
        expected = view.opts["distance"] * math.tan(0.5 * math.radians(view.opts["fov"]))

        assert math.isclose(half_width, expected, rel_tol=1e-6)  # QMatrix4x4 stores float32
    finally:
        _close_widget(view)


def test_orthographic_gl_view_widget_zoom_via_distance_still_scales_apparent_size():
    """Zooming by changing `opts['distance']` (mouse wheel, `GLViewWidget.wheelEvent`) must still
    make a fixed-size object appear larger as the camera gets closer, exactly as it did under
    perspective — even though there is no longer a perspective divide to produce that effect. The
    half-width computed at the pivot (see the previous test) is what does it here instead: halving
    `distance` halves that half-width, so an object of the same world-space size now spans twice the
    fraction of the view it did before."""
    import math

    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._gl_volume_common import OrthographicGLViewWidget

    QApplication.instance() or QApplication([])

    view = OrthographicGLViewWidget()
    try:
        view.resize(400, 400)
        view.setCameraPosition(distance=20.0, elevation=0, azimuth=0)
        viewport = view.getViewport()
        far_matrix = np.array(view.projectionMatrix(viewport, viewport).data()).reshape(4, 4).T

        view.setCameraPosition(distance=10.0, elevation=0, azimuth=0)  # zoom in: half the distance
        near_matrix = np.array(view.projectionMatrix(viewport, viewport).data()).reshape(4, 4).T

        # matrix[0, 0] is 1/half_width, so it doubles when the half-width halves.
        assert math.isclose(near_matrix[0, 0], 2.0 * far_matrix[0, 0], rel_tol=1e-6)
    finally:
        _close_widget(view)


def test_orthographic_gl_view_widget_pan_and_orbit_still_work():
    """`GLViewWidget.pan`/`orbit`/wheel-driven zoom read and write only `opts` (`center`, `distance`,
    `elevation`, `azimuth`, `fov`) and never call `projectionMatrix` themselves — see
    `OrthographicGLViewWidget`'s class docstring — so overriding just that one method must leave
    rotating, zooming and panning working exactly as they do on the base class."""
    from PySide6.QtGui import QVector3D
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._gl_volume_common import OrthographicGLViewWidget

    QApplication.instance() or QApplication([])

    view = OrthographicGLViewWidget()
    try:
        view.resize(400, 300)
        view.setCameraPosition(pos=QVector3D(1.0, 2.0, 3.0), distance=20.0, elevation=30, azimuth=45)

        view.orbit(azim=10, elev=-5)
        assert view.opts["azimuth"] == pytest.approx(55)
        assert view.opts["elevation"] == pytest.approx(25)

        center_before = QVector3D(view.opts["center"])
        view.pan(5, 0, 0, relative="global")
        assert view.opts["center"] == center_before + QVector3D(5, 0, 0)

        distance_before = view.opts["distance"]
        view.opts["distance"] *= 0.999**120  # same update GLViewWidget.wheelEvent applies
        assert view.opts["distance"] < distance_before

        # The projection still reflects opts after all three operations, i.e. nothing above bypassed
        # or broke the override.
        viewport = view.getViewport()
        view.projectionMatrix(viewport, viewport)
    finally:
        _close_widget(view)


def test_orthographic_gl_view_widget_right_drag_pans_and_a_right_click_opens_the_menu():
    """Issue #124, the mouse in the 3D views (Interface, 3D volume): a left drag rotates, a drag with
    the right button pans the image like one with the middle button (which stays), the wheel zooms.
    A right click without a drag still opens the context menu -- the 3D view has none of its own,
    so it is the one of a parent, to which Qt passes the ignored event -- and a right drag opens
    none, also when the platform sends its own menu event at the press (X11) or after the release
    (Windows). A menu from the keyboard is passed on as before."""
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QContextMenuEvent, QMouseEvent, QVector3D
    from PySide6.QtWidgets import QApplication, QWidget

    from lime_apt.app._gl_volume_common import OrthographicGLViewWidget

    app = QApplication.instance() or QApplication([])
    no = Qt.MouseButton.NoButton

    class Parent(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.menus: list[QContextMenuEvent.Reason] = []

        def contextMenuEvent(self, event) -> None:
            self.menus.append(event.reason())
            event.accept()

    def send(view, kind, x, y, button, buttons):
        pos = QPointF(x, y)
        app.sendEvent(view, QMouseEvent(kind, pos, QPointF(view.mapToGlobal(pos.toPoint())), button, buttons, Qt.KeyboardModifier.NoModifier))

    def drag(view, button, path):
        (x0, y0), *moves = path
        send(view, QEvent.Type.MouseButtonPress, x0, y0, button, button)
        for x, y in moves:
            send(view, QEvent.Type.MouseMove, x, y, no, button)
        x1, y1 = path[-1]
        send(view, QEvent.Type.MouseButtonRelease, x1, y1, button, no)

    def platform_menu(view, x=100, y=100, reason=QContextMenuEvent.Reason.Mouse):
        app.sendEvent(view, QContextMenuEvent(reason, QPoint(x, y), view.mapToGlobal(QPoint(x, y))))

    def camera(view):
        return (QVector3D(view.opts["center"]), view.opts["distance"], view.opts["elevation"], view.opts["azimuth"])

    parent = Parent()
    try:
        view = OrthographicGLViewWidget(parent)
        view.resize(400, 300)
        path = [(100, 100), (120, 110), (160, 130)]

        def reset():
            view.setCameraPosition(pos=QVector3D(1.0, 2.0, 3.0), distance=20.0, elevation=30, azimuth=45)

        reset()
        drag(view, Qt.MouseButton.MiddleButton, path)
        middle = camera(view)
        reset()
        start = camera(view)
        drag(view, Qt.MouseButton.RightButton, path)
        platform_menu(view, 160, 130)  # Windows: the menu event comes after the release
        right = camera(view)
        assert right[0] != start[0], "a right drag must pan"
        assert right[0] == middle[0] and right[1:] == start[1:] == middle[1:], "pans like the middle button, nothing else"
        assert parent.menus == [], "a right drag must open no menu"

        reset()
        drag(view, Qt.MouseButton.LeftButton, path)
        left = camera(view)
        assert left[0] == start[0] and left[3] != start[3], "a left drag rotates and does not pan"

        reset()
        send(view, QEvent.Type.MouseButtonPress, 100, 100, Qt.MouseButton.RightButton, Qt.MouseButton.RightButton)
        platform_menu(view)  # X11: the menu event comes at the press, before it is known to be a click
        send(view, QEvent.Type.MouseMove, 101, 100, no, Qt.MouseButton.RightButton)  # less than a drag
        send(view, QEvent.Type.MouseButtonRelease, 101, 100, Qt.MouseButton.RightButton, no)
        platform_menu(view, 101, 100)
        assert parent.menus == [QContextMenuEvent.Reason.Mouse], "a right click opens the menu, once"
        assert camera(view) == start, "a right click moves nothing"

        platform_menu(view, reason=QContextMenuEvent.Reason.Keyboard)
        assert parent.menus[-1] == QContextMenuEvent.Reason.Keyboard and len(parent.menus) == 2
    finally:
        _close_widget(parent)


def test_interface_view_proxigram_axes_are_zoom_axis_items():
    """The proxigram plot's bottom/left axes must be `ZoomAxisItem`s (see _plot_common.py), the
    same as mass_spectrum_view.py's own plot — that's what makes dragging below/beside the plot
    zoom one axis alone, and double-clicking an axis reset that one axis."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._plot_common import ZoomAxisItem
    from lime_apt.app.interface_view import InterfaceView

    QApplication.instance() or QApplication([])

    view = InterfaceView()
    try:

        assert isinstance(view._proxigram_plot.getAxis("bottom"), ZoomAxisItem)
        assert isinstance(view._proxigram_plot.getAxis("left"), ZoomAxisItem)
    finally:
        _close_widget(view)


def test_interface_view_proxigram_uses_rect_mode_zoom_without_losing_right_drag_pan():
    """The proxigram's `ViewBox` must be in `RectMode` (a left-button drag inside the plot draws a
    zoom rectangle, matching mass_spectrum_view.py/saxey_view.py/etc.), and `pan_with_right_drag`
    must still be layered on top of it — the two don't collide since `pan_with_right_drag` only
    ever intercepts the *right* button and leaves left-button dragging (RectMode's own rectangle)
    untouched, per its own docstring; checked here by confirming its override is still the
    ViewBox's `mouseDragEvent`, not pyqtgraph's own."""
    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.interface_view import InterfaceView

    QApplication.instance() or QApplication([])

    view = InterfaceView()
    try:
        view_box = view._proxigram_plot.getViewBox()

        assert view_box.state["mouseMode"] == pg.ViewBox.RectMode
        assert view_box.mouseDragEvent.__name__ == "mouse_drag_event"  # pan_with_right_drag's override
    finally:
        _close_widget(view)


def test_correlations_view_profile_plot_also_uses_rect_mode_zoom():
    """`_profile_plot` (the "PME profile" mode) is the same kind of PME-vs-one-quantity plot as
    interface_view.py's proxigram (that module explicitly mirrors this one's `_show_pme_profile`)
    — it must offer the same RectMode rectangle zoom so the two views don't behave differently for
    the same plot type. `_apply_theme` already styled this view box's rubber band before this
    (`set_rubber_band_color`), which only ever mattered once RectMode was actually turned on."""
    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.correlations_view import CorrelationsView

    QApplication.instance() or QApplication([])

    view = CorrelationsView()
    try:

        assert view._profile_plot.getViewBox().state["mouseMode"] == pg.ViewBox.RectMode
    finally:
        _close_widget(view)


def test_correlations_view_notes_the_bins_of_an_integer_axis():
    """Issue #99: the bin count set is an upper limit for an integer quantity; the view says how
    many bins were used, and says nothing for continuous axes."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.correlation import correlation_axis, correlation_histogram
    from lime_apt.app.correlations_view import CorrelationsView

    QApplication.instance() or QApplication([])

    view = CorrelationsView()
    try:
        view._field_a_combo.setCurrentIndex(view._field_a_combo.findData("multiplicity"))
        view._field_b_combo.setCurrentIndex(view._field_b_combo.findData("mass"))
        mult = np.array([1, 2, 2, 15])
        mass = np.array([10.0, 20.0, 30.0, 40.0])
        ax_a, ax_b = correlation_axis(mult, 200, True), correlation_axis(mass, 200)
        view._show_histogram(
            correlation_histogram(mult, mass, ax_a.n_bins, ax_a.range, ax_b.n_bins, ax_b.range)
        )
        assert not view._bins_note.isHidden()
        text = view._bins_note.text()
        assert "15 bins" in text and "one integer per bin" in text and "upper limit" in text
        assert "m/n" not in text
        assert "Last bin" not in text  # the last bin ends at the maximum: nothing to add
        # the continuous axis (m/n) runs exactly from its minimum to its maximum: edges, image
        # and pan/zoom limits
        assert (view._last_b_edges[0], view._last_b_edges[-1]) == (10.0, 40.0)
        assert view._plot.getViewBox().state["limits"]["yLimits"] == [10.0, 40.0]
        rect = view._image.mapRectToParent(view._image.boundingRect())
        assert (rect.top(), rect.bottom()) == (10.0, 40.0)

        # 15 integers in 4 bins -> 4 integers per bin; the last bin, 13-16, reaches past 15
        view._bins_a_spin.setValue(4)
        ax_a = correlation_axis(mult, 4, True)
        view._show_histogram(
            correlation_histogram(mult, mass, ax_a.n_bins, ax_a.range, ax_b.n_bins, ax_b.range),
            maxima=(15.0, 40.0),
        )
        assert "4 bins, 4 integers per bin" in view._bins_note.text()
        assert "Last bin 13–16, maximum 15." in view._bins_note.text()
    finally:
        _close_widget(view)


def test_correlations_worker_bins_a_continuous_field_with_whole_values_continuously():
    """Issue #99: whether an axis is binned on the whole numbers is a property of the field
    (`_INTEGER_FIELDS`), not concluded from its values: x holds whole numbers only here and is
    still binned from its minimum to its maximum."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.correlations_view import _INTEGER_FIELDS, CorrelationsWorker
    from lime_apt.io.epos import EposData

    QApplication.instance() or QApplication([])

    assert _INTEGER_FIELDS == {"multiplicity", "pslep"}
    n = 601
    values = np.arange(n, dtype=np.float64)
    data = EposData(
        x=values, y=values, z=values, m_n=values + 1, tof=values + 1, v_dc=values + 1,
        v_pulse=values + 1, det_x=values, det_y=values,
        pslep=np.ones(n, dtype=np.uint32), ipp=np.ones(n, dtype=np.uint32),
        mult=np.ones(n, dtype=np.uint32), event=np.arange(n),
    )
    results = []
    worker = CorrelationsWorker(data, "histogram", "x", "multiplicity", 200, 200)
    worker.finished_result.connect(lambda result, mode, direction: results.append(result))
    worker.run()  # on this thread: nothing to wait for
    (result,) = results
    assert result.a_edges.size == 201  # 200 bins, as set (not fitted to the whole numbers)
    assert result.a_edges[0] == 0.0  # not -0.5
    assert result.a_edges[-1] == 600.0  # exactly the maximum
    assert result.counts.sum() == n  # the ion at 600, the maximum, is in the last bin
    assert result.counts[-1, :].sum() >= 1
    assert worker.maxima == (600.0, 1.0)
    del worker


def test_interface_view_reset_view_button_resets_camera_from_stored_bounds():
    """The "Reset view" button must call `GLVolumeScene.reset_camera` with the dataset's stored
    bounds — the same reset `_on_bounds` already does once when a dataset first loads (see
    interface_view.py) — and do nothing before any bounds are known, rather than crash or reset
    to a meaningless default."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.interface_view import InterfaceView

    QApplication.instance() or QApplication([])

    view = InterfaceView()
    try:
        calls = []
        view._scene.reset_camera = lambda bounds: calls.append(bounds)

        view._reset_view_button.click()
        assert calls == []  # no bounds yet — must not crash or fabricate a range

        bounds = (0.0, 10.0, 0.0, 10.0, 0.0, 10.0)
        view._bounds = bounds
        view._reset_view_button.click()
        assert calls == [bounds]
    finally:
        _close_widget(view)


def test_pme_volume_view_reset_view_button_resets_camera_from_stored_bounds():
    """Same guarantee as the InterfaceView test above, for PmeVolumeView — both 3D views must
    behave the same way, per the issue that added this button to both."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.pme_volume_view import PmeVolumeView

    QApplication.instance() or QApplication([])

    view = PmeVolumeView()
    try:
        calls = []
        view._scene.reset_camera = lambda bounds: calls.append(bounds)

        view._reset_view_button.click()
        assert calls == []

        bounds = (0.0, 10.0, 0.0, 10.0, 0.0, 10.0)
        view._bounds = bounds
        view._reset_view_button.click()
        assert calls == [bounds]
    finally:
        _close_widget(view)


def test_pme_volume_view_fix_range_checkbox_is_checked_by_default():
    """Matches the legacy application, which nails its own color axis to 0-1 rather than
    auto-scaling to each dataset's own PME range (see pme_volume_view.py's module docstring)."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.pme_volume_view import PmeVolumeView

    QApplication.instance() or QApplication([])

    view = PmeVolumeView()
    try:
        assert view._fixed_range_checkbox.isChecked()
    finally:
        _close_widget(view)


def test_pme_volume_view_interpolation_defaults_to_100_percent_matching_the_legacy_application():
    """The legacy application always renders its cutting planes with FaceColor Interp — never the
    raw, un-interpolated voxel grid — so DEFAULT_INTERPOLATION_PERCENT and the slider/spin box it
    initializes must default to 100, not 0 (see pme_volume_view.py's module docstring)."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.pme_volume_view import (
        DEFAULT_INTERPOLATION_PERCENT,
        PmeVolumeView,
    )

    QApplication.instance() or QApplication([])

    assert DEFAULT_INTERPOLATION_PERCENT == 100
    view = PmeVolumeView()
    try:
        assert view._interpolation_slider.value() == 100
        assert view._interpolation_spin.value() == 100
        assert view._volume_item._interpolation == 1.0
    finally:
        _close_widget(view)


def test_pme_volume_worker_fixed_range_defaults_to_0_1_not_the_datas_own_min_max():
    """`fixed_range=True` (the default) must give the color-bar levels `(0.0, 1.0)` regardless of
    what PME values the data actually has; `fixed_range=False` must fall back to the previous
    auto-scaling behaviour, the finite data's own min/max. Two voxels with different PME values
    (0.25 and 0.75, neither 0 nor 1) make the two modes give visibly different `lo`/`hi`."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.pme_volume_view import PmeVolumeWorker

    QApplication.instance() or QApplication([])

    # voxel0, x in [0.1, 1.1): 4 ions, 1 with mult>1 -> PME 0.25
    # voxel2, x in [2.1, 3.1): 4 ions, 3 with mult>1 -> PME 0.75
    x = np.array([0.1, 0.2, 0.3, 0.4, 2.1, 2.2, 2.3, 2.4])
    y = np.full(8, 0.1)
    z = np.full(8, 0.1)
    mult = np.array([2, 1, 1, 1, 2, 2, 2, 1])

    def run(fixed_range):
        results = []
        worker = PmeVolumeWorker(x, y, z, mult, 1.0, 1, 0, fixed_range)
        worker.finished_result.connect(results.append)
        worker.run()
        return results[0]

    fixed = run(True)
    assert (fixed.lo, fixed.hi) == (0.0, 1.0)

    auto = run(False)
    assert auto.lo == pytest.approx(0.25)
    assert auto.hi == pytest.approx(0.75)


def test_pme_volume_view_fix_range_checkbox_toggle_renormalizes_without_a_new_worker_run():
    """Toggling the checkbox after a result already exists must re-derive `lo`/`hi` from the
    already-computed `MultiplicityVolume` (`_on_fixed_range_toggled` -> `_reset_color_bar_levels`),
    not trigger a fresh `PmeVolumeWorker` run — the same "display-only, no recompute" rule as
    opacity/colormap changes (see the module docstring)."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.pme_volume_view import PmeVolumeView, PmeVolumeWorker

    QApplication.instance() or QApplication([])

    x = np.array([0.1, 0.2, 0.3, 0.4, 2.1, 2.2, 2.3, 2.4])
    y = np.full(8, 0.1)
    z = np.full(8, 0.1)
    mult = np.array([2, 1, 1, 1, 2, 2, 2, 1])

    view = PmeVolumeView()
    try:
        results = []
        worker = PmeVolumeWorker(x, y, z, mult, 1.0, 1, 0, view._fixed_range_checkbox.isChecked())
        worker.finished_result.connect(results.append)
        worker.run()
        view._on_result(results[0])

        assert (view._last_result.lo, view._last_result.hi) == (0.0, 1.0)  # default: fixed to 0-1

        view._fixed_range_checkbox.setChecked(False)
        assert view._last_result.lo == pytest.approx(0.25)
        assert view._last_result.hi == pytest.approx(0.75)

        view._fixed_range_checkbox.setChecked(True)
        assert (view._last_result.lo, view._last_result.hi) == (0.0, 1.0)
    finally:
        _close_widget(view)


def _depth_profile_ions(n=2000, rising=False):
    """`n` ions like a reconstruction: z runs with the ion sequence, falling from 0 (as in all four
    files examined) or rising from -300; the first half are single ions (PME 0), the second half
    pairs (PME 1)."""
    import numpy as np

    z = np.linspace(-300.0, -250.0, n) if rising else -np.linspace(0.0, 50.0, n)
    mult = np.where(np.arange(n) < n // 2, 1, 2)
    event = np.arange(n)
    return z, mult, event


@pytest.mark.parametrize("rising", [False, True])
def test_pme_volume_profile_along_z_runs_over_the_depth_the_first_ions_at_the_left(rising):
    """The profile along z is drawn over the depth below the top: 0 nm at the left (the first ions of
    the measurement), growing to the right -- whichever way z runs in the dataset (read off its
    correlation with the ion sequence). The first ions here have PME 0, the last PME 1: the curve
    starts low at the left and ends high at the right. Along falling z the bins themselves list the
    deepest first; along rising z the top first."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.pme_volume_view import Z_AXIS, PmeVolumeView, PmeVolumeWorker

    QApplication.instance() or QApplication([])
    z, mult, _event = _depth_profile_ions(rising=rising)
    x = np.zeros(z.size)
    view = PmeVolumeView()
    try:
        view._axis_combo.setCurrentIndex(Z_AXIS)
        view._profile_axis = Z_AXIS
        results = []
        worker = PmeVolumeWorker(x, x, z, mult, 5.0, 1, Z_AXIS, True)
        worker.finished_result.connect(results.append)
        worker.run()
        result = results[0]
        assert result.depth_direction.sign == (1.0 if rising else -1.0) and not result.depth_direction.assumed
        along_z = result.profile.profile
        assert (along_z[0] < along_z[-1]) == rising  # the bins as they come: top first only along rising z
        view._on_result(result)
        edges, pme = view._profile_curve.getData()
        assert edges[0] == pytest.approx(0.0, abs=1e-6) and np.all(np.diff(edges) > 0)
        assert pme[0] == pytest.approx(0.0) and pme[-1] == pytest.approx(1.0)
        assert view._profile_plot.getAxis("bottom").labelText.startswith("Depth below the top")
        assert "from the data" in view._profile_plot.toolTip()
    finally:
        _close_widget(view)


def test_pme_volume_profile_along_x_is_not_turned():
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.pme_volume_view import PmeVolumeView, PmeVolumeWorker

    QApplication.instance() or QApplication([])
    x = np.linspace(0.0, 9.9, 100)
    mult = np.where(x < 5, 1, 2)
    zeros = np.zeros(100)
    view = PmeVolumeView()
    try:
        view._axis_combo.setCurrentIndex(0)
        view._profile_axis = 0
        results = []
        worker = PmeVolumeWorker(x, zeros, zeros, mult, 1.0, 1, 0, True)
        worker.finished_result.connect(results.append)
        worker.run()
        assert results[0].depth_direction is None
        view._update_profile_axis_label()
        view._on_result(results[0])
        shown = view._profile_curve.getData()[0]
        assert shown[0] == pytest.approx(results[0].profile.edges[0])
        assert not view._profile_plot.getAxis("bottom").labelText.startswith("Depth")
    finally:
        _close_widget(view)


def _epos_with_z(tmp_path, rising):
    """An epos with 500 single events, then 500 events of two ions, and z along the ion sequence."""
    import numpy as np
    from synthetic import EPOS_DTYPE, make_epos_file

    from lime_apt.io.epos import read_epos

    path = tmp_path / ("rising.epos" if rising else "falling.epos")
    n = make_epos_file(path, [1] * 500 + [2] * 500, seed=3)
    records = np.fromfile(path, dtype=EPOS_DTYPE)
    records["z"] = np.linspace(-300.0, -250.0, n) if rising else -np.linspace(0.0, 50.0, n)
    records.tofile(path)
    return read_epos(path)


@pytest.mark.parametrize("rising", [False, True])
def test_correlation_view_pme_profile_over_z_runs_over_the_depth_the_first_ions_at_the_left(tmp_path, rising):
    """The PME profile of the correlation view over the reconstruction z, as the worker makes it
    (including the depth direction it reads off the dataset): shown over the depth, the first ions
    at the left; over any other quantity it is drawn as it is."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.correlations_view import (
        CorrelationsView,
        CorrelationsWorker,
    )

    QApplication.instance() or QApplication([])
    epos = _epos_with_z(tmp_path, rising)
    view = CorrelationsView()
    try:
        view._min_ions_spin.setValue(1)
        view._field_a_combo.setCurrentIndex(view._field_a_combo.findData("z"))
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("pme_profile"))

        def run(field):
            results = []
            worker = CorrelationsWorker(epos, "pme_profile", field, "x", 10, 10)
            worker.finished_result.connect(lambda *args: results.append(args))
            worker.run()
            return results[0]

        result, mode, direction = run("z")
        assert direction.sign == (1.0 if rising else -1.0)
        along_z = result.fraction
        assert (along_z[0] < along_z[-1]) == rising  # the bins as they come
        view._on_result(result, mode, direction)
        x, y = view._profile_curve.getData()
        assert np.all(np.diff(x) > 0) and x[0] < 5 and x[-1] > 40
        assert y[0] < y[-1] and y[0] < 0.1 and y[-1] > 0.9
        assert view._profile_plot.getAxis("bottom").labelText.startswith("Depth below the top")
        assert "Depth direction from the data" in view._profile_plot.toolTip()

        # over another quantity, no direction and nothing turned
        view._field_a_combo.setCurrentIndex(view._field_a_combo.findData("x"))
        result, mode, direction = run("x")
        assert direction is None
        view._on_result(result, mode, direction)
        assert view._profile_curve.getData()[0][0] == pytest.approx((result.edges[0] + result.edges[1]) / 2)
        assert not view._profile_plot.getAxis("bottom").labelText.startswith("Depth")
    finally:
        _close_widget(view)


def test_every_axis_showing_the_depth_is_labeled_the_same_way():
    """The field view's course, the PME profile along z and the correlation view's PME profile over
    z: "Depth below the top of the reconstruction (nm)", word for word, without an SI prefix."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._plot_common import DEPTH_AXIS_LABEL, DEPTH_AXIS_UNITS
    from lime_apt.app.correlations_view import CorrelationsView
    from lime_apt.app.field_view import FieldView
    from lime_apt.app.pme_volume_view import PmeVolumeView

    QApplication.instance() or QApplication([])
    assert (DEPTH_AXIS_LABEL, DEPTH_AXIS_UNITS) == ("Depth below the top of the reconstruction", "nm")
    field, pme, correlation = FieldView(), PmeVolumeView(), CorrelationsView()
    try:
        correlation._field_a_combo.setCurrentIndex(correlation._field_a_combo.findData("z"))
        axes = [
            field._course_plot.getAxis("bottom"),
            pme._profile_plot.getAxis("bottom"),
            correlation._profile_plot.getAxis("bottom"),
        ]
        for axis in axes:
            assert axis.labelText == DEPTH_AXIS_LABEL and axis.labelUnits == "nm"
            assert axis.autoSIPrefix is False
        assert len({axis.labelString() for axis in axes}) == 1
        assert "Depth below the top of the reconstruction (nm)" in axes[0].labelString()
    finally:
        _close_widget(field)
        _close_widget(pme)
        _close_widget(correlation)


def test_interface_view_roi_checkbox_and_spin_boxes_start_disabled():
    """The six ROI bound spin boxes and the wireframe box only matter once "Restrict to region"
    is checked; both should start disabled/hidden so an unchecked checkbox does not silently
    suggest an ROI is already narrowing the analysis."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.interface_view import InterfaceView

    QApplication.instance() or QApplication([])

    view = InterfaceView()
    try:

        assert not view._roi_checkbox.isChecked()
        assert not view._roi_box_item.visible()
        for lo_spin, hi_spin in view._roi_spins.values():
            assert not lo_spin.isEnabled()
            assert not hi_spin.isEnabled()

        view._roi_checkbox.setChecked(True)
        assert view._roi_box_item.visible()
        for lo_spin, hi_spin in view._roi_spins.values():
            assert lo_spin.isEnabled()
            assert hi_spin.isEnabled()
    finally:
        _close_widget(view)


def test_interface_worker_roi_restricts_the_local_pme_volume():
    """`InterfaceWorker`'s `roi` must reach `multiplicity_volume` the same way `_recompute` wires
    it up, restricting the built grid (and therefore the isosurface points and plane fit) to the
    given cuboid rather than the whole dataset — see test_multiplicity_volume.py's own roi test
    for the underlying analysis-layer guarantee this exercises through the GUI's worker instead.
    Calls `.run()` directly (never `.start()`), which runs the worker synchronously on the test's
    own thread rather than spinning up a real QThread event loop.
    """
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.interface_view import _FIELD_PME, PME_ONLY, InterfaceWorker

    QApplication.instance() or QApplication([])

    # Same layout as test_multiplicity_volume.py's module-level X/Y/Z/MULT.
    x = np.array([0.1, 0.2, 0.3, 0.4, 2.5, 2.6])
    y = np.full(6, 0.1)
    z = np.full(6, 0.1)
    mult = np.array([2, 2, 1, 1, 3, 1])

    results = []
    failures = []
    worker = InterfaceWorker(
        x, y, z, _FIELD_PME, None, None, -1, mult, 1.0, 1, None, 0.4,
        roi=((0.0, 2.0), (0.0, 1.0), (0.0, 1.0)),
        proxigram_quantities=PME_ONLY,
        proxigram_bin_width=0.5,
        proxigram_max_distance=5.0,
        event=np.arange(x.size),
    )
    worker.finished_result.connect(results.append)
    worker.failed.connect(failures.append)
    worker.run()

    assert not failures, failures
    assert len(results) == 1
    result = results[0]
    assert list(result.x_edges) == [0.1, 1.1]


def test_interface_view_fix_range_checkbox_is_checked_by_default():
    """Same guarantee as PmeVolumeView's own copy of this control (see its docstring) — both
    local PME and concentration are fractions naturally bounded to [0, 1], so the legacy
    application's fixed range applies equally to both fields this view can show."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.interface_view import InterfaceView

    QApplication.instance() or QApplication([])

    view = InterfaceView()
    try:
        assert view._fixed_range_checkbox.isChecked()
    finally:
        # not left to the garbage collector: a live view torn down inside gc.collect() corrupted the
        # heap (0xc0000374) in 7 of 8 runs once the view had the cylinder ROI's widgets (issue #127)
        _close_widget(view)


def test_interface_view_interpolation_defaults_to_100_percent_matching_pme_volume_view():
    """The two views are deliberately kept equal here (see interface_view.py's module docstring's
    DEFAULT_INTERPOLATION_PERCENT comment) — both render the same kind of GLVolumeItem, and the
    legacy application always interpolates regardless of which field or view is shown."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.interface_view import (
        DEFAULT_INTERPOLATION_PERCENT as INTERFACE_DEFAULT,
    )
    from lime_apt.app.interface_view import InterfaceView
    from lime_apt.app.pme_volume_view import (
        DEFAULT_INTERPOLATION_PERCENT as PME_DEFAULT,
    )

    QApplication.instance() or QApplication([])

    assert INTERFACE_DEFAULT == PME_DEFAULT == 100
    view = InterfaceView()
    try:
        assert view._interpolation_slider.value() == 100
        assert view._interpolation_spin.value() == 100
        assert view._volume_item._interpolation == 1.0
    finally:
        _close_widget(view)


def test_interface_worker_fixed_range_defaults_to_0_1_not_the_fields_own_min_max():
    """Same guarantee as `pme_volume_view.PmeVolumeWorker`'s own copy of this behaviour, for the
    local-PME field here (identical `multiplicity_volume` data, so the same two voxel PME values,
    0.25 and 0.75, distinguish the two modes)."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.interface_view import _FIELD_PME, PME_ONLY, InterfaceWorker

    QApplication.instance() or QApplication([])

    x = np.array([0.1, 0.2, 0.3, 0.4, 2.1, 2.2, 2.3, 2.4])
    y = np.full(8, 0.1)
    z = np.full(8, 0.1)
    mult = np.array([2, 1, 1, 1, 2, 2, 2, 1])

    def run(fixed_range):
        results = []
        worker = InterfaceWorker(
            x, y, z, _FIELD_PME, None, None, -1, mult, 1.0, 1, None, 0.4,
            roi=None, proxigram_quantities=PME_ONLY, proxigram_bin_width=0.5,
            proxigram_max_distance=5.0, fixed_range=fixed_range, event=np.arange(x.size),
        )
        worker.finished_result.connect(results.append)
        worker.run()
        return results[0]

    fixed = run(True)
    assert (fixed.lo, fixed.hi) == (0.0, 1.0)

    auto = run(False)
    assert auto.lo == pytest.approx(0.25)
    assert auto.hi == pytest.approx(0.75)


def test_interface_view_field_and_proxigram_quantity_default_to_local_pme():
    """Issue #33: the field used to default to Concentration; both it and the independent
    proxigram quantities (issue #148: a selection) must now default to Local PME alone, which needs
    no range file."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.proxigram_quantities import PME
    from lime_apt.app._proxigram_quantities import default_selection
    from lime_apt.app.interface_view import _FIELD_PME, InterfaceView

    QApplication.instance() or QApplication([])

    view = InterfaceView()
    try:
        assert view._field_combo.currentData() == _FIELD_PME
        assert view._quantity_button.selection() == default_selection()
        assert [q.kind for q in view._proxigram_quantities()] == [PME]
    finally:
        _close_widget(view)


def test_interface_view_field_change_updates_color_bar_label():
    """The color bar's label must track the field, including the target species name once one
    is selected — not just the generic word "concentration" (issue #33)."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.interface_view import _FIELD_CONCENTRATION, InterfaceView

    QApplication.instance() or QApplication([])

    view = InterfaceView()
    try:
        assert view._color_bar.getAxis("left").labelText == "local PME"

        view._species_combo.addItem("Sb", userData=0)
        view._field_combo.setCurrentIndex(view._field_combo.findData(_FIELD_CONCENTRATION))
        assert view._color_bar.getAxis("left").labelText == "Sb concentration"
    finally:
        _close_widget(view)


def test_interface_view_proxigram_quantity_change_recomputes_proxigram_only():
    """Choosing a proxigram quantity (issue #148: checking it in the menu) must call the
    lightweight proxigram-only recompute, never the full one that would also rebuild the
    field/isosurface/plane; the PME plot keeps its label."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.interface_view import InterfaceView

    QApplication.instance() or QApplication([])

    view = InterfaceView()
    try:
        assert view._proxigram_plot.getAxis("left").labelText == "local PME"

        full_calls = []
        proxigram_calls = []
        view._recompute = lambda: full_calls.append(1)
        view._recompute_proxigram = lambda: proxigram_calls.append(1)

        view._quantity_button.set_choices(["Sb"], ["Sb"])
        assert proxigram_calls == []  # the choices alone change nothing
        view._quantity_button.actions_by_key()["ion:Sb"].trigger()

        assert view._quantity_button.selection()["ions"] == ["Sb"]
        assert proxigram_calls == [1]
        assert full_calls == []
    finally:
        _close_widget(view)


def test_interface_view_species_combo_enabled_only_for_a_concentration_field():
    """The target species combo is enabled exactly when the field is a concentration (with a range
    file). Issue #33 had made it depend on the proxigram quantity as well; since issue #148 the
    proxigram's ions are chosen on their own (`_quantity_button`), so an ion in the proxigram does
    not need the target species."""
    from types import SimpleNamespace

    from PySide6.QtWidgets import QApplication

    from lime_apt.app.interface_view import (
        _FIELD_CONCENTRATION,
        _FIELD_PME,
        InterfaceView,
    )

    QApplication.instance() or QApplication([])

    view = InterfaceView()
    try:
        view._dataset = SimpleNamespace(ranges=object())  # has_ranges=True; only .ranges is read here
        view._update_concentration_option_availability()  # set_dataset's own effect, since we skipped it
        view._recompute_proxigram = lambda: None
        view._quantity_button.set_choices(["Sb"], ["Sb"])

        def set_both(field, proxigram_ion):
            view._field_combo.setCurrentIndex(view._field_combo.findData(field))
            view._quantity_button.set_selection({"pme": not proxigram_ion, "ions": ["Sb"] if proxigram_ion else [], "elements": []})

        set_both(_FIELD_PME, False)
        assert not view._species_combo.isEnabled()

        set_both(_FIELD_CONCENTRATION, False)
        assert view._species_combo.isEnabled()

        set_both(_FIELD_PME, True)
        assert not view._species_combo.isEnabled()

        set_both(_FIELD_CONCENTRATION, True)
        assert view._species_combo.isEnabled()
    finally:
        _close_widget(view)


def test_interface_worker_decoupled_field_concentration_proxigram_pme():
    """Issue #33's actual purpose: field=concentration (defining the interface chemically) with
    proxigram=local PME (measuring multi-hit behaviour across it) must work in one worker run —
    the combination a field-linked proxigram could never have produced."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.multiplicity import MultiplicityProxigram
    from lime_apt.app.interface_view import (
        _FIELD_CONCENTRATION,
        PME_ONLY,
        InterfaceWorker,
    )
    from lime_apt.io.rrng import RrngData

    QApplication.instance() or QApplication([])

    # A 1.0 nm voxel grid, 5 voxels along x (each ion offset a small, safe margin inside its own
    # bin so _cube_edges' own data-derived edges cannot merge adjacent voxels) x 2 x 2 along y/z,
    # replicated identically across y/z so the only field gradient is along x. Species A's count
    # per x-voxel rises 0, 1, 2, 3, 4 out of 4 ions -> concentration 0.0, 0.25, 0.5, 0.75, 1.0,
    # crossing threshold=0.6 once, between voxel 2 and 3, along x only -- matching
    # test_isosurface_points_on_a_linear_field's own "known crossings" construction, just built
    # from ions instead of a hand-built field array. mult alternates so the PME proxigram has
    # something non-trivial to show once the plane exists.
    x_bases = [0.0, 1.0, 2.0, 3.0, 4.5]  # last one nudged so the x-span rounds up to 5 voxels
    offsets = [0.1, 0.2, 0.3, 0.4]
    mult_pattern = [1, 1, 2, 1]

    xs, ys, zs, species, mults = [], [], [], [], []
    for y_base in (0.0, 1.1):
        for z_base in (0.0, 1.1):
            for i, x_base in enumerate(x_bases):
                n_species_a = i  # 0..4 ions out of 4 are species A -> concentration i/4
                for k, offset in enumerate(offsets):
                    xs.append(x_base + offset)
                    ys.append(y_base + 0.3)
                    zs.append(z_base + 0.3)
                    species.append(0 if k < n_species_a else 1)
                    mults.append(mult_pattern[k])

    x = np.array(xs)
    y = np.array(ys)
    z = np.array(zs)
    species = np.array(species)
    mult = np.array(mults)
    m_n = np.where(species == 0, 1.0, 2.0)  # species A ranges [0.5, 1.5), species B [1.5, 2.5)

    ranges = RrngData(
        species_names=["A", "B"],
        species_colors=[None, None],
        species_composition=[(("A", 1),), (("B", 1),)],
        n_atoms=np.array([1, 1]),
        range_lower=np.array([0.5, 1.5]),
        range_upper=np.array([1.5, 2.5]),
        range_species=np.array([0, 1]),
        overlaps=[],
    )

    worker = InterfaceWorker(
        x, y, z, _FIELD_CONCENTRATION, m_n, ranges, 0, mult, 1.0, 1, None, 0.6,
        roi=None, proxigram_quantities=PME_ONLY, proxigram_bin_width=0.5, proxigram_max_distance=2.0,
        event=np.arange(x.size),
    )
    results = []
    failures = []
    worker.finished_result.connect(results.append)
    worker.failed.connect(failures.append)
    worker.run()

    assert not failures, failures
    result = results[0]
    assert result.plane is not None
    assert result.points.shape[0] >= 3
    assert isinstance(result.proxigram.first, MultiplicityProxigram)


def _pme_gradient_interface_points():
    """5 x-voxels (1.0 nm grid) x 2 y x 2 z, each voxel holding 4 ions whose mult>1 fraction rises
    0, 0.25, 0.5, 0.75, 1.0 along x, crossing threshold=0.6 once between voxel 2 and 3 -- the same
    construction as test_interface_worker_decoupled_field_concentration_proxigram_pme, but driving
    local PME instead of concentration, for tests that need a valid field=PME plane to check
    ProxigramWorker's result against InterfaceWorker's own. Returns (x, y, z, mult).
    """
    import numpy as np

    x_bases = [0.0, 1.0, 2.0, 3.0, 4.5]
    offsets = [0.1, 0.2, 0.3, 0.4]
    xs, ys, zs, mults = [], [], [], []
    for y_base in (0.0, 1.1):
        for z_base in (0.0, 1.1):
            for i, x_base in enumerate(x_bases):
                n_multi = i  # 0..4 ions out of 4 have mult > 1 -> local PME i/4
                for k, offset in enumerate(offsets):
                    xs.append(x_base + offset)
                    ys.append(y_base + 0.3)
                    zs.append(z_base + 0.3)
                    mults.append(2 if k < n_multi else 1)
    return np.array(xs), np.array(ys), np.array(zs), np.array(mults)


def test_interface_worker_and_proxigram_worker_agree_on_concentration_proxigram_given_the_same_plane():
    """The central assurance behind splitting off ProxigramWorker (issue #33): for the same plane,
    the same ions and the same settings, it must produce exactly the same ConcentrationProxigram
    as the field=PME/proxigram=concentration branch of the full InterfaceWorker run that fit that
    plane in the first place."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.interface import ConcentrationProxigram
    from lime_apt.app._proxigram_quantities import shown_quantities
    from lime_apt.app.interface_view import (
        _FIELD_PME,
        InterfaceWorker,
        ProxigramWorker,
    )
    from lime_apt.io.rrng import RrngData

    QApplication.instance() or QApplication([])

    x, y, z, mult = _pme_gradient_interface_points()
    # Species split unrelated to the PME gradient that defines the plane -- only the proxigram
    # computation itself is under test here, not the isosurface.
    species = np.arange(x.size) % 2
    m_n = np.where(species == 0, 1.0, 2.0)
    ranges = RrngData(
        species_names=["A", "B"],
        species_colors=[None, None],
        species_composition=[(("A", 1),), (("B", 1),)],
        n_atoms=np.array([1, 1]),
        range_lower=np.array([0.5, 1.5]),
        range_upper=np.array([1.5, 2.5]),
        range_species=np.array([0, 1]),
        overlaps=[],
    )
    bin_width = 0.5
    max_distance = 2.0
    quantities = shown_quantities({"pme": False, "ions": ["A"], "elements": []}, ranges.species_names, ())

    full_worker = InterfaceWorker(
        x, y, z, _FIELD_PME, m_n, ranges, 0, mult, 1.0, 1, None, 0.6,
        roi=None, proxigram_quantities=quantities,
        proxigram_bin_width=bin_width, proxigram_max_distance=max_distance,
        event=np.arange(x.size),
    )
    full_results = []
    full_worker.finished_result.connect(full_results.append)
    full_worker.failed.connect(lambda msg: pytest.fail(msg))
    full_worker.run()

    full_result = full_results[0]
    assert full_result.plane is not None
    assert isinstance(full_result.proxigram.first, ConcentrationProxigram)

    light_worker = ProxigramWorker(
        x, y, z, mult, m_n, ranges, quantities,
        full_result.plane, bin_width, max_distance, event=np.arange(x.size),
    )
    light_results = []
    light_worker.finished_result.connect(light_results.append)
    light_worker.failed.connect(lambda msg: pytest.fail(msg))
    light_worker.run()

    light_proxigram = light_results[0]
    assert isinstance(light_proxigram.first, ConcentrationProxigram)
    np.testing.assert_array_equal(light_proxigram.edges, full_result.proxigram.edges)
    np.testing.assert_array_equal(light_proxigram.n_ions, full_result.proxigram.n_ions)
    np.testing.assert_array_equal(light_proxigram.fraction, full_result.proxigram.fraction)


def test_interface_worker_and_proxigram_worker_agree_on_pme_proxigram_given_the_same_plane():
    """Same assurance as the concentration case above, for proxigram=local PME: ProxigramWorker
    must reproduce exactly the MultiplicityProxigram the full InterfaceWorker run produced
    alongside the plane it fit."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.multiplicity import MultiplicityProxigram
    from lime_apt.app.interface_view import (
        _FIELD_PME,
        PME_ONLY,
        InterfaceWorker,
        ProxigramWorker,
    )

    QApplication.instance() or QApplication([])

    x, y, z, mult = _pme_gradient_interface_points()
    bin_width = 0.5
    max_distance = 2.0

    full_worker = InterfaceWorker(
        x, y, z, _FIELD_PME, None, None, -1, mult, 1.0, 1, None, 0.6,
        roi=None, proxigram_quantities=PME_ONLY,
        proxigram_bin_width=bin_width, proxigram_max_distance=max_distance,
        event=np.arange(x.size),
    )
    full_results = []
    full_worker.finished_result.connect(full_results.append)
    full_worker.failed.connect(lambda msg: pytest.fail(msg))
    full_worker.run()

    full_result = full_results[0]
    assert full_result.plane is not None
    assert isinstance(full_result.proxigram.first, MultiplicityProxigram)

    light_worker = ProxigramWorker(
        x, y, z, mult, None, None, PME_ONLY,
        full_result.plane, bin_width, max_distance, event=np.arange(x.size),
    )
    light_results = []
    light_worker.finished_result.connect(light_results.append)
    light_worker.failed.connect(lambda msg: pytest.fail(msg))
    light_worker.run()

    light_proxigram = light_results[0]
    assert isinstance(light_proxigram.first, MultiplicityProxigram)
    np.testing.assert_array_equal(light_proxigram.edges, full_result.proxigram.edges)
    np.testing.assert_array_equal(light_proxigram.n_ions, full_result.proxigram.n_ions)
    np.testing.assert_array_equal(light_proxigram.fraction, full_result.proxigram.fraction)


def test_interface_view_target_species_change_routes_to_correct_recompute():
    """_on_target_species_changed: a species change must trigger the full recompute when the
    field is concentration (the species affects the field itself), and no recompute at all
    otherwise -- also with an ion among the proxigram's quantities, which since issue #148 is
    chosen on its own and does not follow the target species (issue #33 had a proxigram-only
    recompute for a concentration proxigram)."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.interface_view import (
        _FIELD_CONCENTRATION,
        _FIELD_PME,
        InterfaceView,
    )

    QApplication.instance() or QApplication([])

    view = InterfaceView()
    try:
        view._species_combo.blockSignals(True)
        view._species_combo.addItem("A", userData=0)
        view._species_combo.addItem("B", userData=1)
        view._species_combo.blockSignals(False)

        full_calls = []
        proxigram_calls = []
        view._recompute = lambda: full_calls.append(1)
        view._recompute_proxigram = lambda: proxigram_calls.append(1)

        view._quantity_button.set_choices(["A", "B"], ["A", "B"])

        def set_field_and_proxigram(field, proxigram):
            view._field_combo.setCurrentIndex(view._field_combo.findData(field))
            ions = ["A"] if proxigram == _FIELD_CONCENTRATION else []
            view._quantity_button.set_selection({"pme": not ions, "ions": ions, "elements": []})

        def change_species():
            view._species_combo.setCurrentIndex(1 if view._species_combo.currentIndex() == 0 else 0)

        set_field_and_proxigram(_FIELD_PME, _FIELD_PME)
        full_calls.clear()
        proxigram_calls.clear()
        change_species()
        assert full_calls == []
        assert proxigram_calls == []

        set_field_and_proxigram(_FIELD_PME, _FIELD_CONCENTRATION)
        full_calls.clear()
        proxigram_calls.clear()
        change_species()
        assert full_calls == []
        assert proxigram_calls == []

        set_field_and_proxigram(_FIELD_CONCENTRATION, _FIELD_PME)
        full_calls.clear()
        proxigram_calls.clear()
        change_species()
        assert full_calls == [1]
        assert proxigram_calls == []

        set_field_and_proxigram(_FIELD_CONCENTRATION, _FIELD_CONCENTRATION)
        full_calls.clear()
        proxigram_calls.clear()
        change_species()
        assert full_calls == [1]
        assert proxigram_calls == []
    finally:
        _close_widget(view)


def test_interface_view_proxigram_bin_width_and_max_distance_only_recompute_proxigram():
    """Issue #33 moved these two controls from the full recompute path to the lightweight one --
    they don't affect the field, isosurface or plane fit any more than the proxigram quantity does
    -- a behavior change beyond the literal ask that deserves its own test."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.interface_view import InterfaceView

    QApplication.instance() or QApplication([])

    view = InterfaceView()
    try:
        full_calls = []
        proxigram_calls = []
        view._recompute = lambda: full_calls.append(1)
        view._recompute_proxigram = lambda: proxigram_calls.append(1)

        view._proxigram_bin_width_spin.setValue(view._proxigram_bin_width_spin.value() + 0.1)
        view._proxigram_max_distance_spin.setValue(view._proxigram_max_distance_spin.value() + 1.0)

        assert full_calls == []
        assert proxigram_calls == [1, 1]
    finally:
        _close_widget(view)


def test_dataset_from_synthetic_epos(tmp_path):
    """Dataset derives n_ions/n_events/label from a loaded EposData; no window is created."""
    from lime_apt.app.load_worker import Dataset
    from lime_apt.core.number_format import format_number
    from lime_apt.io.epos import read_epos

    multiplicities = [1, 1, 2, 3, 1, 2]
    path = tmp_path / "synthetic.epos"
    make_epos_file(path, multiplicities, seed=0)

    dataset = Dataset(name=path.name, epos=read_epos(path), ranges=None)

    assert dataset.n_ions == sum(multiplicities)
    assert dataset.n_events == len(multiplicities)
    assert dataset.n_species is None
    assert dataset.label() == (
        f"{path.name}  ({format_number(sum(multiplicities), grouped=True)} ions, {format_number(len(multiplicities), grouped=True)} events)"
    )


_SAMPLE_RRNG = """\
[Ions]
Number=2
Ion1=Fe
Ion2=O

[Ranges]
Number=2
Range1=15.4000 15.6000 Vol:0.01000 O:1 Color:FF0000
Range2=54.0000 55.0000 Vol:0.01669 Fe:1 Color:00FFFF
"""


def test_dataset_effective_ranges_without_disabled_species_is_the_same_object(tmp_path):
    """No species deselected (the default) is the common case; effective_ranges should not copy."""
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    epos_path = tmp_path / "synthetic.epos"
    make_epos_file(epos_path, [1, 1], seed=0)
    rrng_path = tmp_path / "sample.rrng"
    rrng_path.write_text(_SAMPLE_RRNG)

    dataset = Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=read_rrng(rrng_path))

    assert dataset.effective_ranges is dataset.ranges


def test_dataset_effective_ranges_excludes_disabled_species(tmp_path):
    """A species added to disabled_species must disappear from effective_ranges, not from ranges."""
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    epos_path = tmp_path / "synthetic.epos"
    make_epos_file(epos_path, [1, 1], seed=0)
    rrng_path = tmp_path / "sample.rrng"
    rrng_path.write_text(_SAMPLE_RRNG)

    dataset = Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=read_rrng(rrng_path))
    dataset.disabled_species.add("Fe")

    assert dataset.ranges.species_names == ["O", "Fe"]  # untouched, still the full file
    assert list(dataset.effective_ranges.range_lower) == [15.4]
    assert dataset.effective_ranges.species_names == ["O", "Fe"]  # indices stay aligned


def test_voxel_grid_shape_matches_cube_edges_convention():
    """`_voxel_grid_shape` must agree with `multiplicity_volume`'s own bin count, since the
    warning it feeds is only meaningful if it predicts the grid `multiplicity_volume` actually builds."""
    import numpy as np

    from lime_apt.analysis.multiplicity import multiplicity_volume
    from lime_apt.app.pme_volume_view import _voxel_grid_shape

    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 500)
    y = rng.uniform(0, 7, 500)
    z = rng.uniform(0, 13, 500)
    mult = rng.integers(1, 3, 500)

    bounds = (float(x.min()), float(x.max()), float(y.min()), float(y.max()), float(z.min()), float(z.max()))
    bin_size = 1.5

    result = multiplicity_volume(x, y, z, mult, bin_size)
    assert _voxel_grid_shape(bounds, bin_size) == result.pme_volume.shape


def test_pme_index_nan_voxels_are_invalid():
    import numpy as np

    from lime_apt.app.pme_volume_view import _pme_index

    pme = np.array([[[0.0, 1.0, np.nan]]])
    idx, valid, lo, hi = _pme_index(pme)

    assert idx.shape == (1, 1, 3)
    assert list(valid[0, 0]) == [True, True, False]
    assert lo == 0.0
    assert hi == 1.0


def test_pme_index_explicit_levels_clamp_outside_the_range():
    """`_pme_index(pme, lo, hi)` must normalize over the *given* range, matching what the color bar
    shows once its levels are dragged away from the data's own min/max (issue #10) — otherwise the
    volume and the color bar it is supposedly labeled by disagree."""
    import numpy as np

    from lime_apt.app.pme_volume_view import _pme_index

    pme = np.array([[[0.0, 0.5, 1.0]]])
    idx, valid, lo, hi = _pme_index(pme, lo=0.25, hi=0.75)

    assert (lo, hi) == (0.25, 0.75)
    assert list(valid[0, 0]) == [True, True, True]
    # below lo and above hi clamp to the border indices (0 and 255);
    # the midpoint of [lo, hi] lands exactly on the middle of the LUT.
    assert list(idx[0, 0]) == [0, 127, 255]


def test_combinations_to_matrix_is_symmetric_and_masks_missing_cells():
    """`_combinations_to_matrix` must place each pair at both `[s0, s1]` and `[s1, s0]`
    (order-independence is the whole point of a multiplicity-2 combination), and leave
    every other cell `NaN` rather than 0 -- a 0 would read as "no deviation", not "no data"."""
    import numpy as np

    from lime_apt.app.coevaporation_view import _combinations_to_matrix

    combinations = np.array([[0, 1], [1, 1]])
    values = np.array([2.5, -1.0])

    matrix = _combinations_to_matrix(combinations, values, n_species=3)

    assert matrix[0, 1] == 2.5
    assert matrix[1, 0] == 2.5
    assert matrix[1, 1] == -1.0
    assert np.isnan(matrix[0, 0])
    assert np.isnan(matrix[2, 2])
    assert np.isnan(matrix[0, 2])


def test_combinations_to_matrix_empty_combinations_is_all_nan():
    import numpy as np

    from lime_apt.app.coevaporation_view import _combinations_to_matrix

    matrix = _combinations_to_matrix(np.array([]), np.array([]), n_species=2)

    assert matrix.shape == (2, 2)
    assert np.all(np.isnan(matrix))


def test_pulse_gap_histogram_one_bin_per_pulse_below_the_cap():
    """Below `_MAX_BINS`, every bin must be exactly one pulse wide -- matching the legacy
    PulseHistogram's per-pulse resolution (see the module docstring)."""
    import numpy as np

    from lime_apt.app.pulse_statistics_view import _pulse_gap_histogram

    pulse_gaps = np.array([1, 1, 2, 5, 5, 5])
    edges, counts = _pulse_gap_histogram(pulse_gaps)

    assert list(edges) == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert list(counts) == [0, 2, 1, 0, 0, 3]


def test_pulse_gap_histogram_caps_bin_count_for_a_large_outlier():
    """A single huge outlier gap must not blow up the bin count past `_MAX_BINS` -- it should
    widen the bin instead of producing one point per pulse out to the outlier."""
    import numpy as np

    from lime_apt.app.pulse_statistics_view import _MAX_BINS, _pulse_gap_histogram

    pulse_gaps = np.array([1, 2, 3, 1_000_000])
    edges, counts = _pulse_gap_histogram(pulse_gaps)

    assert counts.size <= _MAX_BINS
    assert counts.sum() == pulse_gaps.size
    assert edges[0] == 0.0
    assert edges[-1] >= pulse_gaps.max()


def test_pulse_gap_histogram_empty_input():
    import numpy as np

    from lime_apt.app.pulse_statistics_view import _pulse_gap_histogram

    edges, counts = _pulse_gap_histogram(np.array([]))

    assert list(edges) == [0.0, 1.0]
    assert list(counts) == [0]


def test_rgba_from_index_nan_voxels_are_transparent_and_alpha_is_applied():
    import numpy as np

    from lime_apt.app.pme_volume_view import _pme_index, _rgba_from_index

    pme = np.array([[[0.0, 1.0, np.nan]]])
    idx, valid, _lo, _hi = _pme_index(pme)
    rgba = _rgba_from_index(idx, valid, "viridis", alpha=42)

    assert rgba.shape == (1, 1, 3, 4)
    assert rgba[0, 0, 0, 3] == 42
    assert rgba[0, 0, 1, 3] == 42
    assert rgba[0, 0, 2, 3] == 0


def test_scalar_volume_texture_carries_the_scalar_and_its_validity_but_no_colour():
    """The volume texture must hold *data*, not colours: the normalized index in red and a
    validity flag in green, so that GL_LINEAR averages field values and the fragment shader
    can look the colour up afterwards. A colour there instead is what desaturates the render
    (see `_gl_volume_common`'s module docstring)."""
    import numpy as np

    from lime_apt.app._gl_volume_common import scalar_field_index, scalar_volume_texture

    pme = np.array([[[0.0, 1.0, np.nan]]])
    idx, valid, _lo, _hi = scalar_field_index(pme)
    data = scalar_volume_texture(idx, valid, alpha=42)

    assert data.shape == (1, 1, 3, 4)
    # red: the scalar, spanning the full 0-255 index range
    assert list(data[0, 0, :, 0]) == [0, 255, 0]
    # green: validity, 255/0 — not the colour channel it would be in an RGBA volume
    assert list(data[0, 0, :, 1]) == [255, 255, 0]
    # alpha: the flat opacity, zeroed on the NaN voxel
    assert list(data[0, 0, :, 3]) == [42, 42, 0]


def test_scalar_volume_texture_premultiplies_the_scalar_by_validity():
    """Red and alpha must be forced to 0 on an invalid voxel whatever `idx` says there, since
    the shader's normalized convolution divides the filtered red by the filtered green (same
    scheme as `analysis.interface.smooth_volume`). A stale value left in red would enter that
    average with full weight instead of none, biasing every neighbouring fragment toward it —
    so this must not depend on `scalar_field_index` happening to leave a 0 behind."""
    import numpy as np

    from lime_apt.app._gl_volume_common import scalar_volume_texture

    idx = np.array([[[10, 200, 200]]], dtype=np.uint8)
    valid = np.array([[[True, True, False]]])

    data = scalar_volume_texture(idx, valid, alpha=42)

    assert list(data[0, 0, :, 0]) == [10, 200, 0]  # red zeroed despite idx saying 200
    assert list(data[0, 0, :, 1]) == [255, 255, 0]
    assert list(data[0, 0, :, 3]) == [42, 42, 0]


def test_color_table_rgba_is_one_opaque_row_of_the_colormap():
    """The colormap reaches the GPU as its own lookup table rather than baked into the volume.
    One row of COLOR_TABLE_SIZE entries (glTexImage2D's height-1 layout — GLSL ES 3.00 has no
    sampler1D), matching the colormap exactly and fully opaque, since the opacity lives in the
    volume texture and would otherwise be applied twice."""
    import numpy as np

    from lime_apt.app._gl_volume_common import (
        COLOR_TABLE_SIZE,
        color_table_rgba,
        get_colormap,
    )

    table = color_table_rgba("viridis")
    expected = get_colormap("viridis").getLookupTable(0.0, 1.0, nPts=COLOR_TABLE_SIZE, alpha=False)

    assert table.shape == (1, COLOR_TABLE_SIZE, 4)
    assert table.dtype == np.ubyte
    assert np.array_equal(table[0, :, :3], expected)
    assert np.all(table[0, :, 3] == 255)


def test_plane_quad_vertices_spans_points_with_margin_and_lies_on_the_plane():
    """The quad `_plane_quad_vertices` builds must actually sit on the fitted plane (every
    corner's signed distance to it is ~0) and must cover the isosurface points' own extent
    plus some margin, not just exactly bound them (points must sit strictly inside the quad,
    not on its edge)."""
    import numpy as np

    from lime_apt.analysis.interface import fit_plane, signed_distance_to_plane
    from lime_apt.app.interface_view import _plane_quad_vertices

    rng = np.random.default_rng(0)
    n = 200
    xs = rng.uniform(-5, 5, n)
    ys = rng.uniform(-5, 5, n)
    zs = np.full(n, 3.0)  # exactly flat, at z=3
    points = np.stack([xs, ys, zs], axis=-1)

    plane = fit_plane(points, orient_towards=(0.0, 0.0, 10.0))
    vertices = _plane_quad_vertices(plane, points, margin=0.1)

    assert vertices.shape == (4, 3)
    distances = signed_distance_to_plane(vertices[:, 0], vertices[:, 1], vertices[:, 2], plane)
    assert np.allclose(distances, 0.0, atol=1e-9)

    # Every point must lie strictly within the quad's (x, y) bounding box —
    # the margin guarantees this even for points exactly at the data's own
    # extremes (xs/ys range over [-5, 5]).
    assert vertices[:, 0].min() < xs.min()
    assert vertices[:, 0].max() > xs.max()
    assert vertices[:, 1].min() < ys.min()
    assert vertices[:, 1].max() > ys.max()


def test_plane_quad_vertices_degenerate_extent_still_returns_a_quad():
    """Collinear input points make `fit_plane`'s SVD degenerate (its normal is then an arbitrary
    direction perpendicular to the line, not a well-defined plane), which gives one of
    `_plane_quad_vertices`'s two in-plane basis directions exactly zero extent. That must not
    produce a zero-size (or NaN) quad — `_plane_quad_vertices` falls back to a fixed span (1.0)
    along any axis whose margin would otherwise be zero, so the quad stays a proper 2D shape."""
    import numpy as np

    from lime_apt.analysis.interface import fit_plane
    from lime_apt.app.interface_view import _plane_quad_vertices

    points = np.array([[0.0, 0.0, 3.0], [1.0, 0.0, 3.0], [2.0, 0.0, 3.0]])  # collinear along x
    plane = fit_plane(points, orient_towards=(0.0, 0.0, 10.0))
    vertices = _plane_quad_vertices(plane, points)

    assert vertices.shape == (4, 3)
    assert np.all(np.isfinite(vertices))
    # Exactly the two in-plane world axes should vary (the plane's normal
    # happens to align with a world axis for this input, so that third axis
    # is constant across all four vertices); neither in-plane axis may have
    # collapsed to zero extent.
    span = vertices.max(axis=0) - vertices.min(axis=0)
    assert np.sum(span > 0) == 2


def test_axis_counts_text_reports_each_axis_share_of_the_total():
    """`_axis_counts_text` formats `isosurface_points`' per-axis crossing counts as the plane
    summary shows them: a lopsided split (mostly one axis, as for a well-resolved planar
    interface) versus a roughly even one (isotropic noise, see isosurface_points' docstring)
    must both be legible from the text, not just the raw counts."""
    import numpy as np

    from lime_apt.app.interface_view import _axis_counts_text

    lopsided = _axis_counts_text(np.array([90, 5, 5]))
    assert lopsided == "x: 90 (90%), y: 5 (5%), z: 5 (5%)"

    even = _axis_counts_text(np.array([10, 10, 10]))
    assert even == "x: 10 (33%), y: 10 (33%), z: 10 (33%)"


def test_axis_counts_text_handles_zero_total_without_dividing_by_zero():
    import numpy as np

    from lime_apt.app.interface_view import _axis_counts_text

    assert _axis_counts_text(np.array([0, 0, 0])) == "x: 0, y: 0, z: 0"


def test_saxey_view_significance_explains_the_control_and_reports_excluded_events(tmp_path):
    """"Significance" mode explains the event-mixing control and, like the pair correlation
    view, reports how many multi-hit events had no partner of the same multiplicity: here a
    single 4-fold event among doubles. Switching back to the raw histogram hides that note."""
    import time

    from PySide6.QtWidgets import QApplication

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.saxey_view import SaxeyView
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])
    epos_path = tmp_path / "saxey_exclusion.epos"
    make_epos_file(epos_path, [1, 2] * 500 + [4], seed=0)
    dataset = Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=None)

    def wait():
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            app.processEvents()
            worker = view._worker
            if worker is not None and not worker.isRunning() and view._last_edges is not None:
                app.processEvents()
                return
            time.sleep(0.01)
        raise AssertionError("Saxey worker did not finish")

    view = _showing(SaxeyView())
    try:
        view.set_dataset(dataset)
        wait()
        assert view._exclusion_label.isHidden()

        view._mode_combo.setCurrentIndex(view._mode_combo.findData("significance"))
        wait()
        assert view._error_banner.isHidden()
        assert "randomly chosen ion" in view._explanation_label._details
        assert "same multiplicity" in view._explanation_label._details
        assert not view._exclusion_label.isHidden()
        assert view._exclusion_label.text().startswith("1 multiple event (6 ion pairs) had")

        view._mode_combo.setCurrentIndex(view._mode_combo.findData("raw"))
        wait()
        assert view._exclusion_label.isHidden()
    finally:
        _close_widget(view)


def test_saxey_view_range_bands_have_species_color_transparency_and_tooltip(tmp_path):
    """Issue #29: with "Show ranges" on, every range is a band on both axes in its species'
    color from the range file (grey for a range without one), semi-transparent, with the
    species name and mass range as its tooltip. The checkbox switches the bands off again."""
    import time

    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._plot_common import NO_COLOR_FALLBACK, adapt_species_color
    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.saxey_view import BAND_BORDER_ALPHA, BAND_FILL_ALPHA, SaxeyView
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    app = QApplication.instance() or QApplication([])
    epos_path = tmp_path / "saxey_bands.epos"
    make_epos_file(epos_path, [1, 2] * 500, seed=0)
    rrng_path = tmp_path / "bands.rrng"
    rrng_path.write_text(
        "[Ions]\nNumber=3\nIon1=Fe\nIon2=O\nIon3=Cu\n[Ranges]\nNumber=4\n"
        "Range1=15.4000 15.6000 Vol:0.01000 O:1 Color:FF0000\n"
        "Range2=54.0000 55.0000 Vol:0.01669 Fe:1 Color:00FFFF\n"
        "Range3=56.0000 56.5000 Vol:0.01669 Fe:1 Color:00FFFF\n"
        "Range4=63.0000 63.5000 Vol:0.01000 Cu:1\n"
    )
    ranges = read_rrng(rrng_path)
    dataset = Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=ranges)

    view = _showing(SaxeyView())
    try:
        view._mass_hi_spin.setValue(100.0)
        view.set_dataset(dataset)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and (
            view._last_edges is None or (view._worker is not None and view._worker.isRunning())
        ):
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        assert view._range_bands == []

        view._range_bands_checkbox.setChecked(True)
        assert len(view._range_bands) == 2 * 4  # a vertical and a horizontal band per range

        expected = {
            "O": adapt_species_color(QColor("#FF0000")),
            "Fe": adapt_species_color(QColor("#00FFFF")),
            "Cu": adapt_species_color(QColor(*NO_COLOR_FALLBACK)),
        }
        seen = set()
        for band in view._range_bands:
            name = band.toolTip().split(":")[0]
            color = expected[name]
            fill, border = band.brush.color(), band.lines[0].pen.color()
            assert (fill.red(), fill.green(), fill.blue()) == (color.red(), color.green(), color.blue())
            assert (border.red(), border.green(), border.blue()) == (color.red(), color.green(), color.blue())
            assert fill.alphaF() == pytest.approx(BAND_FILL_ALPHA, abs=0.005)
            assert border.alphaF() == pytest.approx(BAND_BORDER_ALPHA, abs=0.005)
            assert 0 < fill.alpha() < border.alpha() < 255
            lo, hi = band.getRegion()
            assert f"{lo:.4f} - {hi:.4f} Da" in band.toolTip()
            seen.add((name, band.orientation))
        assert seen == {(n, o) for n in expected for o in ("vertical", "horizontal")}

        view._range_bands_checkbox.setChecked(False)
        assert view._range_bands == []
    finally:
        _close_widget(view)


def test_pair_correlation_view_multiplicity_range_defaults_to_full_and_restricts_the_right_curves(tmp_path):
    """Issue #30: the multiplicity range defaults to 2..largest multiplicity (the unrestricted
    result); "from" never exceeds "to"; mode 1 reports the range in the exclusion line, mode 2
    names it in the legend of the multiples curve only; both explain it."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.detector_view import PairCorrelationView
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])
    epos_path = tmp_path / "pair_view_mult.epos"
    rng = np.random.default_rng(0)
    make_epos_file(epos_path, rng.choice([1, 2, 3, 3, 4], size=3000).tolist() + [6], seed=0)
    dataset = Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=None)

    view = _showing(PairCorrelationView())
    try:
        view.set_dataset(dataset)
        _wait_for_worker(app, view)
        assert (view._multiplicity.min_spin.value(), view._multiplicity.max_spin.value()) == (2, 6)
        assert view._multiplicity.current() is None
        full = view._last_result
        assert full.multiplicity_range is None
        assert "multiplicity range" in view._explanation_label._details

        # "from" pushes "to" along, "to" pushes "from" down; one recompute each.
        view._multiplicity.min_spin.setValue(4)
        _wait_for_worker(app, view)
        assert view._multiplicity.max_spin.value() == 6 and view._last_result.multiplicity_range == (4, 6)
        view._multiplicity.max_spin.setValue(3)
        assert view._multiplicity.min_spin.value() == 3
        view._multiplicity.min_spin.setValue(3)
        view._multiplicity.max_spin.setValue(3)
        _wait_for_worker(app, view)
        assert view._last_result.multiplicity_range == (3, 3)
        assert view._last_result.real_hist.sum() < full.real_hist.sum()
        # The lone 6-fold event is outside the range, so nothing is excluded for lack of a partner.
        assert view._exclusion_label.isHidden()

        view._multiplicity.min_spin.setValue(3)
        view._multiplicity.max_spin.setValue(6)
        _wait_for_worker(app, view)
        assert not view._exclusion_label.isHidden()
        assert "of multiplicity 3–6" in view._exclusion_label.text()

        # Mode 2: legend of the multiples curve names the range, the singles curve's does not.
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("successive_singles"))
        _wait_for_worker(app, view)
        assert view._last_result.multiplicity_range == (3, 6)
        assert view._legend.getLabel(view._multiple_curve).text.startswith(
            "Within multiple events, multiplicity 3–6 ("
        )
        assert "multiplicity" not in view._legend.getLabel(view._single_curve).text
        assert "multiplicity range" in view._explanation_label._details

        # Back to the full range: no range in the legend.
        view._multiplicity.min_spin.setValue(2)
        _wait_for_worker(app, view)
        assert view._last_result.multiplicity_range is None
        assert "multiplicity" not in view._legend.getLabel(view._multiple_curve).text
    finally:
        _close_widget(view)


def test_pair_correlation_and_dead_time_control_rows_wrap_instead_of_forcing_a_wide_minimum_size():
    """Follow-up to #30 (same cause as #16): the pair correlation view's single control row
    (mode, window, multiplicity range, bin width, y range, log, reset) had a minimum width of
    1241 px before #30 and 1483 px with the multiplicity range -- the sum of its controls --
    which `_CurrentPageSizeMixin` turned into the main window's minimum width. Wrapped by
    `wrap_controls_row` it is that of its widest control group. Every control must still be
    part of the view, and each caption must stay with its control (no group is split).

    Issue #32 added the color-range fields to the Saxey and Correlations rows, which
    then measured 1490 and 1466 px (1056 and 1032 px before); they wrap the same way now."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.correlations_view import CorrelationsView
    from lime_apt.app.detector_view import DeadTimeView, PairCorrelationView
    from lime_apt.app.saxey_view import SaxeyView
    from lime_apt.app.succession_view import SuccessionView

    QApplication.instance() or QApplication([])

    for view_cls in (PairCorrelationView, DeadTimeView, SaxeyView, CorrelationsView, SuccessionView):
        view = view_cls()
        try:
            assert view.minimumSizeHint().width() < 600
        finally:
            _close_widget(view)

    view = _showing(PairCorrelationView())
    try:
        for control in (
            view._mode_combo,
            view._parameter_spin,
            view._multiplicity.min_spin,
            view._multiplicity.max_spin,
            view._bin_width_spin,
            view._y_min_spin,
            view._y_max_spin,
            view._log_checkbox,
            view._reset_zoom_button,
        ):
            assert view.isAncestorOf(control)
        # "Multiplicity: from to" are bundled in one group widget, so they wrap as one.
        assert view._multiplicity.min_spin.parentWidget() is view._multiplicity.max_spin.parentWidget()
        assert view._multiplicity.min_spin.parentWidget() is not view
    finally:
        _close_widget(view)


def test_dead_time_view_multiplicity_range_replaces_the_single_restriction(tmp_path):
    """The dead-time view has the same "Multiplicity: from ... to ..." control as the pair
    correlation view: full range by default (the unrestricted histogram), one multiplicity is
    from == to and gives the pairs of that multiplicity only."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.detector import dead_time_histogram
    from lime_apt.app.detector_view import DeadTimeView
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])
    epos_path = tmp_path / "dead_time_mult.epos"
    rng = np.random.default_rng(1)
    make_epos_file(epos_path, rng.choice([1, 2, 3, 3, 4], size=2000).tolist(), seed=0)
    epos = read_epos(epos_path)
    dataset = Dataset(name=epos_path.name, epos=epos, ranges=None)

    def wait(view):
        import time

        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            app.processEvents()
            if view._worker is not None and not view._worker.isRunning() and view._pairs is not None:
                app.processEvents()
                return
            time.sleep(0.01)
        raise AssertionError("dead-time worker did not finish")

    view = _showing(DeadTimeView())
    try:
        # Full ToF range: the synthetic ToF differences are not the default window's business.
        view._tof_limit_spin.setValue(view._tof_limit_spin.minimum())
        view.set_dataset(dataset)
        wait(view)
        assert (view._multiplicity.min_spin.value(), view._multiplicity.max_spin.value()) == (2, 4)
        assert view._multiplicity.current() is None
        assert not hasattr(view, "_multiplicity_checkbox")

        view._multiplicity.min_spin.setValue(3)
        wait(view)
        view._multiplicity.max_spin.setValue(3)
        wait(view)
        i, j = view._pairs
        limit = view._current_tof_limit()
        bins = view._bins_spin.value()
        expected = dead_time_histogram(
            epos.det_x, epos.det_y, epos.tof, i, j,
            distance_bins=bins,
            tof_bins=np.linspace(0.0, limit, bins + 1) if limit is not None else bins,
            mult=epos.mult, multiplicity=3,
        )
        with np.errstate(divide="ignore"):
            expected_image = np.where(expected.counts > 0, np.log10(expected.counts), np.nan)
        assert view._multiplicity.current() == (3, 3)
        assert view._error_banner.isHidden()
        assert np.array_equal(view._image.image, expected_image, equal_nan=True)
        assert np.count_nonzero(np.isfinite(expected_image)) > 0
    finally:
        _close_widget(view)


def test_format_value_with_error_rounds_the_error_to_one_or_two_digits_and_the_value_to_match():
    """Issue #31: the error keeps two significant digits if it starts with 1, else one; the value
    is rounded to the same decimal place; a zero error gets two decimals; non-finite -> dash."""
    from lime_apt.app._value_tile_common import format_value_with_error as fmt

    assert fmt(47.3145, 0.1234, "%") == "47.31 ± 0.12 %"
    assert fmt(47.3145, 0.0345, "%") == "47.31 ± 0.03 %"
    assert fmt(47.3145, 0.19, "%") == "47.31 ± 0.19 %"
    assert fmt(47.3145, 0.2, "%") == "47.3 ± 0.2 %"
    assert fmt(47.3145, 3.4, "%") == "47 ± 3 %"
    assert fmt(47.3145, 0.96, "%") == "47 ± 1 %"  # 0.96 rounds up to 1: no decimal left
    assert fmt(66.9, 9.6, "%") == "67 ± 10 %"
    assert fmt(12.0, 0.0, "%") == "12.00 ± 0.00 %"
    assert fmt(float("nan"), 1.0, "%") == "–"
    assert fmt(47.3, float("nan"), "%") == "47.30 %"
    assert fmt(1.234, 0.056) == "1.23 ± 0.06"


def test_multiplicity_view_tiles_show_pme_and_corrected_pme_with_rounded_uncertainty(tmp_path):
    """Issue #31: "PME" and "PME (corrected)" are tiles outside the plot, showing value +- error
    rounded to the error, updated on every recompute and variant change; the old small labels
    are gone; the corrected tile records the efficiency it used.

    Hand computation for 600 single and 200 double events: 1000 ions, 400 in multi-hit events,
    PME = 40 %. Error over events (ratio estimator): residuals -0.4 (600 singles) and
    2 - 0.8 = 1.2 (200 doubles), sum of squares 96 + 288 = 384, Var = 800/799 * 384 / 1000^2
    -> 1.961 % -> "40.0 +- 2.0 %" (leading digit 1: two digits). The old binomial error,
    sqrt(0.4 * 0.6 / 1000) = 1.549 %, was too small.
    Corrected for epsilon = 0.8 +- 0.05, n_max = 2: n2 = D / eps^2 = 312.5 true doubles,
    n1 = (S - 2 eps (1 - eps) n2) / eps = 625, PME = 2 n2 / (n1 + 2 n2) = 50 %. Epsilon part:
    at eps = 0.85 / 0.75 it is 0.5314 / 0.4686, half the spread 3.137 %. Statistical part:
    d PME / d T = (-0.0004, 0.0008) (n ([n > 1] - PME) / 1250); through R^T = [[0.8, 0],
    [0.32, 0.64]] per observed event w = (-0.0005, 0.0015); Var = 800/799 * (600 * 0.0005^2
    + 200 * 0.0015^2) -> 2.451 %. Total sqrt(3.137^2 + 2.451^2) = 3.981 % -> "50 +- 4 %"."""
    import time

    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.multiplicity import multiplicity_statistics_ranged_only
    from lime_apt.app._value_tile_common import format_value_with_error
    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.multiplicity_view import MultiplicityView
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import assign_species, read_rrng

    app = QApplication.instance() or QApplication([])
    ipp = [1] * 600 + [2] * 200
    np.random.default_rng(0).shuffle(ipp)
    epos_path = tmp_path / "tiles.epos"
    make_epos_file(epos_path, ipp, seed=0)
    epos = read_epos(epos_path)
    rrng_path = tmp_path / "tiles.rrng"
    rrng_path.write_text(
        "[Ions]\nNumber=1\nIon1=X\n[Ranges]\nNumber=1\nRange1=1.0000 60.0000 Vol:0.01000 X:1 Color:FF0000\n"
    )
    ranges = read_rrng(rrng_path)

    def wait(view):
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            app.processEvents()
            if view._worker is not None and not view._worker.isRunning():
                app.processEvents()
                return
            time.sleep(0.01)
        raise AssertionError("multiplicity worker did not finish")

    view = _showing(MultiplicityView())
    try:
        # The control rows still wrap beside the tiles: no wide minimum width.
        assert view.minimumSizeHint().width() < 600

        # No dataset: dashes, nothing else on the tiles.
        assert view._pme_tile.value_label.text() == "–"
        assert view._corrected_pme_tile.value_label.text() == "–"
        assert not hasattr(view, "_pme_label") and not hasattr(view, "_corrected_pme_label")

        view.set_dataset(Dataset(name=epos_path.name, epos=epos, ranges=ranges))
        wait(view)
        assert view._pme_tile.value_label.text() == "40.0 ± 2.0 %"
        assert view._corrected_pme_tile.value_label.text() == "–"  # correction off
        # Outside the plot: the tiles are not inside the splitter with the plot.
        assert not view._plot.isAncestorOf(view._pme_tile)
        from PySide6.QtCore import QPoint

        view.resize(1000, 700)
        view.show()
        app.processEvents()
        tile_top_left = view._pme_tile.mapTo(view, QPoint(0, 0))
        tile_bottom_right = view._corrected_pme_tile.mapTo(
            view, QPoint(view._corrected_pme_tile.width(), 0)
        )
        assert tile_top_left.y() < view._plot.mapTo(view, QPoint(0, 0)).y()  # above the plot
        assert tile_bottom_right.x() > view.width() - 40  # right-aligned

        view._efficiency_spin.setValue(0.80)
        view._efficiency_err_spin.setValue(0.05)
        view._correction_checkbox.setChecked(True)
        assert view._corrected_pme_tile.value_label.text() == "50 ± 4 %"
        assert view._corrected_pme_tile.detail_label.text() == "ε = 0.80 ± 0.05, n_max = 2"
        assert not view._corrected_pme_tile.detail_label.isHidden()
        # The tooltip names both parts of the error.
        tooltip = view._corrected_pme_tile.toolTip()
        assert "± 3.98 % in total = ± 3.14 % from ε and ± 2.45 % statistical" in tooltip
        assert "lower bound" not in view._pme_tile.toolTip()
        assert "over events" in view._pme_tile.toolTip()
        # Info card details and every tooltip describe the calculation over events; nothing
        # still calls the error binomial or a lower bound, or says the statistics are missing.
        assert "calculated over events" in view._explanation_label._details
        from PySide6.QtWidgets import QWidget

        texts = [w.toolTip() for w in view.findChildren(QWidget)] + [view._explanation_label._details]
        for text in texts:
            assert "binomial" not in text.lower()
            assert "lower bound" not in text.lower()
            assert "not included" not in text

        # A different efficiency updates the corrected tile at once.
        view._efficiency_spin.setValue(0.90)
        assert view._corrected_pme_tile.value_label.text() != "50 ± 4 %"
        assert view._corrected_pme_tile.detail_label.text().startswith("ε = 0.90")
        view._efficiency_spin.setValue(0.80)

        # Variant change: both tiles follow the new statistics (only ranged ions count).
        view._variant_combo.setCurrentIndex(view._variant_combo.findData("ranged_only"))
        wait(view)
        species_index = assign_species(epos.m_n, ranges, on_overlap="mark")
        stats = multiplicity_statistics_ranged_only(epos.mult, epos.event, species_index)
        expected = format_value_with_error(stats.pme * 100, stats.pme_err * 100, "%")
        assert view._pme_tile.value_label.text() == expected
        assert expected != "40.0 ± 2.0 %"
        assert view._corrected_pme_tile.value_label.text() != "50 ± 4 %"
        assert view._corrected_pme_tile.value_label.text() != "–"

        # Correction off again: the corrected tile is empty, the PME tile stays.
        view._correction_checkbox.setChecked(False)
        assert view._corrected_pme_tile.value_label.text() == "–"
        assert view._pme_tile.value_label.text() == expected
    finally:
        _close_widget(view)


def test_multiplicity_view_table_errors_small_fractions_width_and_variant_field(tmp_path):
    """Issue #31 follow-up.

    - Ion-count errors are over events, m * sqrt(events), shown with thousands separators.
    - A fraction below 0.01 % is shown with two significant digits, never as "0.00%".
    - With the counts of a measured dataset (7-digit ion counts, 11 multiplicities), every column is
      visible without a horizontal scroll bar at a window width of 1400 px.
    - The Variant field depends only on a range file, not on the efficiency correction; when
      it is disabled its tooltip says why.
    """
    import time

    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.multiplicity import MultiplicityStatistics
    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.multiplicity_view import MultiplicityView, _format_fraction
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    assert _format_fraction(0.7873) == "78.73%"
    assert _format_fraction(0.0001) == "0.01%"
    assert _format_fraction(0.000028) == "0.0028%"
    assert _format_fraction(0.0000034) == "0.00034%"
    assert _format_fraction(0.0) == "0.00%"

    app = QApplication.instance() or QApplication([])
    epos_path = tmp_path / "table.epos"
    make_epos_file(epos_path, [1] * 300 + [2] * 40 + [3] * 3, seed=0)
    epos = read_epos(epos_path)
    rrng_path = tmp_path / "table.rrng"
    rrng_path.write_text(
        "[Ions]\nNumber=1\nIon1=X\n[Ranges]\nNumber=1\nRange1=1.0000 60.0000 Vol:0.01000 X:1 Color:FF0000\n"
    )

    def wait(view):
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            app.processEvents()
            if view._worker is not None and not view._worker.isRunning() and view._last_result is not None:
                app.processEvents()
                return
            time.sleep(0.01)
        raise AssertionError("multiplicity worker did not finish")

    view = _showing(MultiplicityView())
    try:
        show_at(view, 1400, 800)

        # Without a range file: Variant disabled, and the tooltip says why.
        view.set_dataset(Dataset(name="a", epos=epos, ranges=None))
        wait(view)
        assert not view._variant_combo.isEnabled()
        assert "range file" in view._variant_combo.toolTip()
        assert view._table.item(1, 1).text() == f"80 ± {2 * np.sqrt(40):.0f}"  # 2 * sqrt(40 events)
        assert view._table.item(2, 1).text() == f"9 ± {3 * np.sqrt(3):.0f}"

        # With one: enabled, also with the efficiency correction on.
        view._correction_checkbox.setChecked(True)
        view.set_dataset(Dataset(name="b", epos=epos, ranges=read_rrng(rrng_path)))
        wait(view)
        assert view._variant_combo.isEnabled()
        assert "range file" not in view._variant_combo.toolTip()
        view._correction_checkbox.setChecked(False)
        view._correction_checkbox.setChecked(True)
        assert view._variant_combo.isEnabled()

        # The table of a measured dataset (all ions): the columns fit at 1400 px.
        m = np.arange(1, 12)
        events = np.array([2547472, 317088, 16917, 676, 49, 15, 7, 5, 2, 2, 1])
        ions = m * events
        niai = MultiplicityStatistics(
            multiplicities=m, n_ions=int(ions.sum()), n_events=int(events.sum()),
            ion_counts=ions, ion_counts_err=m * np.sqrt(events), ion_fraction=ions / ions.sum(),
            event_counts=events, event_counts_err=np.sqrt(events),
            event_fraction=events / events.sum(), pme=0.2127, pme_err=0.0003,
        )
        view._on_result(niai)
        app.processEvents()
        assert view._table.item(0, 1).text() == "2547472 ± 1596"
        assert view._table.item(10, 2).text() == "0.00034%"
        assert view._table.horizontalScrollBar().maximum() == 0
        # Also after the splitter is dragged (or restored) to a narrow table pane.
        splitter = view._table_pane.parentWidget()
        splitter.setSizes([1300, 100])
        app.processEvents()
        assert view._table.horizontalScrollBar().maximum() == 0
        assert splitter.sizes()[0] >= 600  # the plot keeps most of the width
    finally:
        _close_widget(view)


@pytest.mark.parametrize(
    "module, class_name",
    [
        ("lime_apt.app.multiplicity_view", "MultiplicityView"),
        ("lime_apt.app.correlations_view", "CorrelationsView"),
        ("lime_apt.app.interface_view", "InterfaceView"),
        ("lime_apt.app.composition_view", "CompositionView"),
        ("lime_apt.app.pme_volume_view", "PmeVolumeView"),
    ],
)
def test_views_with_pme_or_pmi_errors_describe_them_as_over_events(module, class_name):
    """Follow-up to #31: every view that shows a PME, PMI, concentration or composition error
    (or, for the PME volume, none) no longer calls it binomial or a lower bound in its info card
    or any tooltip, in every mode; the ones that show errors say they are taken over events."""
    import importlib

    from PySide6.QtWidgets import QApplication, QComboBox, QWidget

    QApplication.instance() or QApplication([])
    view = getattr(importlib.import_module(module), class_name)()
    try:
        texts = []
        combos = [view._mode_combo] if hasattr(view, "_mode_combo") else [None]
        for combo in combos:
            for index in range(combo.count() if isinstance(combo, QComboBox) else 1):
                if combo is not None:
                    combo.setCurrentIndex(index)
                label = view._explanation_label
                texts += [label._summary, label._details]
                texts += [w.toolTip() for w in view.findChildren(QWidget)]
        for text in texts:
            assert "binomial" not in text.lower(), text
            assert "lower bound" not in text.lower(), text
        if class_name != "PmeVolumeView":
            assert any("over events" in text for text in texts)
    finally:
        _close_widget(view)


def _layout_snapshot(view_widget, color_bar):
    """What the pixel position of a color bar level depends on."""
    return (
        view_widget.size(),
        view_widget.sceneRect(),
        color_bar.getViewBox().sceneBoundingRect(),
        color_bar.getViewBox().viewRange(),
    )


def _settle_layout(view_widget, color_bar, timeout=30.0):
    """Process events until the plot's geometry has stopped changing.

    `SquarePlotWidget` squares its drawing area in a chain of `QTimer.singleShot(0)` passes: set
    the width, let the layout run, measure again, until the width fits. After anything that
    changes the chrome (a mode switch, a recompute, a resize) the plot widget is resized over
    several event-loop passes, and how many of them the loop has run when a test reads a pixel
    position depends on how busy the machine is: measured at 743, 743 and 807 px wide against 775
    once settled, with the color bar 32 px off sideways. A press computed from such a transient
    geometry lands beside the handle, on the axis, which then takes the drag. Each pass moves
    the chain on by one step whatever the load, so a run of unchanged passes means it is done."""
    import time

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    deadline = time.monotonic() + timeout
    previous, unchanged = None, 0
    while unchanged < 5:
        assert time.monotonic() < deadline, "the plot's geometry never settled"
        app.processEvents()
        time.sleep(0.002)
        current = _layout_snapshot(view_widget, color_bar)
        unchanged = unchanged + 1 if current == previous else 0
        previous = current


def _color_bar_point_now(view_widget, color_bar, level):
    """The widget pixel of `level` on `color_bar` for the geometry as it is right now."""
    from PySide6.QtCore import QPointF

    scene_point = color_bar.getViewBox().mapViewToScene(QPointF(0.5, level))
    return view_widget.mapFromScene(scene_point)


def _close_color_levels_control(control):
    """Delete the fields and captions of a `ColorLevelsControl` a test built on its own: in a view
    they sit in its layout and go with it; built bare, they are parentless, and the ones the
    control shows would stay open as windows of their own (issue #42, leftover guard)."""
    for widget in (
        control.min_label, control.max_label, control.half_width_label,
        control.min_spin, control.max_spin, control.half_width_spin,
    ):
        _close_widget(widget)


def _color_bar_point(view_widget, color_bar, level):
    """The widget pixel of `level` on `color_bar` (whose view box works in value units), once the
    plot's geometry has settled."""
    _settle_layout(view_widget, color_bar)
    return _color_bar_point_now(view_widget, color_bar, level)


def _color_bar_level_at(view_widget, color_bar, point):
    """The value under widget pixel `point` on `color_bar`."""
    return color_bar.getViewBox().mapSceneToView(view_widget.mapToScene(point)).y()


def _color_bar_pixel(view_widget, color_bar):
    """How much one pixel of `color_bar` is worth, in its value units."""
    from PySide6.QtCore import QPoint

    point = _color_bar_point(view_widget, color_bar, float(sum(color_bar.levels()) / 2))
    return abs(
        _color_bar_level_at(view_widget, color_bar, point)
        - _color_bar_level_at(view_widget, color_bar, point + QPoint(0, 1))
    )


def _click_color_bar(view_widget, color_bar, level, double=False):
    """A real left click (or double-click) on `color_bar` at `level`; returns the value under
    the pixel actually clicked."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    point = _color_bar_point(view_widget, color_bar, level)
    # Read before clicking: afterwards the bar adapts its displayed range.
    clicked = _color_bar_level_at(view_widget, color_bar, point)
    if double:
        # What a real double-click sends: press, release, double-click press, release --
        # pyqtgraph delivers the double click only on that last release. After the
        # double-click interval, so Qt does not pair the first press with an earlier click.
        QTest.qWait(QApplication.doubleClickInterval() + 100)
        QTest.mousePress(view_widget.viewport(), Qt.MouseButton.LeftButton, pos=point)
        QTest.mouseRelease(view_widget.viewport(), Qt.MouseButton.LeftButton, pos=point)
        QTest.mouseDClick(view_widget.viewport(), Qt.MouseButton.LeftButton, pos=point)
        QTest.mouseRelease(view_widget.viewport(), Qt.MouseButton.LeftButton, pos=point)
    else:
        QTest.mouseClick(view_widget.viewport(), Qt.MouseButton.LeftButton, pos=point)
    QTest.qWait(50)
    return clicked


def _send_viewport_mouse(view_widget, kind, pos, button, buttons):
    """One mouse event to the plot's viewport, delivered synchronously (see `_drag_color_bar`)."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    viewport = view_widget.viewport()
    event = QMouseEvent(kind, QPointF(pos), QPointF(viewport.mapToGlobal(pos)), button, buttons,
                        Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(viewport, event)


def _send_scene_move(view_widget, pos, buttons):
    """A mouse move to the plot's viewport that pyqtgraph's scene takes, and a check that it did.

    pyqtgraph drops every move that comes less than `1000 / mouseRateLimit` ms (10 ms) after the
    last one it took (`GraphicsScene._moveEventIsAllowed`); a dropped move is neither hover nor
    drag. So wait until the scene accepts moves again -- the state, not a fixed time -- and assert
    that it took this one."""
    import importlib
    import time

    import pyqtgraph as pg
    from PySide6.QtCore import QEvent, Qt

    scene = view_widget.scene()
    get_millis = importlib.import_module("pyqtgraph.GraphicsScene.GraphicsScene").getMillis
    rate = pg.getConfigOption("mouseRateLimit")
    delay = 1000.0 / rate if rate > 0 else 0.0
    deadline = time.monotonic() + 5.0
    while get_millis() - scene._lastMoveEventTime < delay:
        assert time.monotonic() < deadline, "pyqtgraph's scene never accepted another mouse move"
        time.sleep(0.001)
    before = scene._lastMoveEventTime
    _send_viewport_mouse(view_widget, QEvent.Type.MouseMove, pos, Qt.MouseButton.NoButton, buttons)
    assert delay == 0.0 or scene._lastMoveEventTime != before, f"the scene dropped the move to {pos}"


def _drag_color_bar(view_widget, color_bar, from_level, to_level, steps=12):
    """A left-button drag of the handle at `from_level` on `color_bar` to `to_level` (hover, press,
    several moves, release), through the plot's viewport, its `QGraphicsView` and pyqtgraph's scene
    as a user's drag goes; returns the value under the release pixel at the moment of release.

    The events are sent synchronously, not with `QTest.mouseMove`/`mousePress` (issue #102): on
    Windows `QTest.mouseMove` without a pressed button moves the real cursor (`QCursor::setPos`) and
    its move arrives later, through the window system, and the `qWait` pauses between the steps
    let in whatever else the window system has: moves of the real mouse, which pyqtgraph also
    counts against its rate limit (a test move right after one is dropped). A drag on the color bar
    failed once that way in a full run, the bound left where it was; it was not reproduced in
    2700 repetitions under CPU load, with and without moving the mouse over the window. Sent
    synchronously, with no event processing between press and release, nothing can come in
    between. Each step checks the state it needs and fails naming the step that did not take:
    the handle under the pointer after the hover, the handle grabbed by the drag before the
    release, the drag over after it -- instead of a bound silently left where it was."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    start = _color_bar_point(view_widget, color_bar, from_level)
    end = _color_bar_point(view_widget, color_bar, to_level)
    window = view_widget.window()
    assert QTest.qWaitForWindowExposed(window), "the plot's window is not on screen"
    scene = view_widget.scene()
    handle = min(color_bar.handles, key=lambda line: abs(line.value() - from_level))
    assert abs(handle.value() - from_level) < 1e-6 * max(1.0, abs(from_level)), (
        f"no handle at {from_level}: {[line.value() for line in color_bar.handles]}"
    )

    _send_scene_move(view_widget, start, none)
    assert handle.mouseHovering, f"the handle at {from_level} is not under the pointer at {start}"
    _send_viewport_mouse(view_widget, QEvent.Type.MouseButtonPress, start, left, left)
    assert scene.mouseGrabberItem() is None and len(scene.clickEvents) == 1, "the press did not reach the scene"
    for k in range(1, steps + 1):
        _send_scene_move(view_widget, start + (end - start) * k / steps, left)
    assert scene.dragItem is handle and handle.moving, (
        f"the drag did not grab the handle at {from_level} (dragging {type(scene.dragItem).__name__})"
    )
    # Read before releasing: on release the bar adapts its displayed range, which changes
    # which value a pixel stands for.
    released = _color_bar_level_at(view_widget, color_bar, end)
    _send_viewport_mouse(view_widget, QEvent.Type.MouseButtonRelease, end, left, none)
    assert scene.dragItem is None and not handle.moving, "the release did not end the drag"
    QApplication.processEvents()
    return released


def test_saxey_color_bar_click_double_click_fields_symmetry_and_recompute(tmp_path):
    """Issue #32 on the Saxey view: a click on the color bar moves the nearer bound there, a
    double-click sets both back to auto; "Color min/max" (counts, the bar is log10) and the
    bar follow each other; in "Significance" one "Color ±" field and both bounds symmetric
    about 0; a user-set range survives a recompute (bin width), a mode switch resets it."""
    import time

    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.saxey_view import SaxeyView
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])
    epos_path = tmp_path / "saxey_colors.epos"
    make_epos_file(epos_path, [1, 2, 3] * 700, seed=0)
    dataset = Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=None)

    def wait():
        time.sleep(0.05)
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            app.processEvents()
            if view._worker is not None and not view._worker.isRunning() and view._last_edges is not None:
                app.processEvents()
                return
            time.sleep(0.01)
        raise AssertionError("Saxey worker did not finish")

    view = _showing(SaxeyView())
    try:
        view.resize(900, 800)
        view.show()
        view._mass_hi_spin.setValue(210.0)
        view._bin_width_spin.setValue(2.0)
        view.set_dataset(dataset)
        wait()
        control, bar = view._color_levels, view._color_bar
        auto_lo, auto_hi = bar.levels()
        assert control.is_auto()
        assert control.min_spin.text() == "auto" and control.max_spin.text() == "auto"
        assert control.min_spin.isVisibleTo(view) and not control.half_width_spin.isVisibleTo(view)

        # Click near the top: the upper bound moves there, the lower stays auto.
        target = auto_lo + 0.8 * (auto_hi - auto_lo)
        clicked = _click_color_bar(view._plot, bar, target)
        lo, hi = bar.levels()
        assert lo == auto_lo
        # The bound is the clicked value as a whole count (the field has no decimals).
        assert np.isclose(hi, np.log10(max(round(10**clicked), 1)))
        assert control.min_spin.text() == "auto"
        assert np.isclose(control.max_spin.value(), round(10**hi))  # whole counts, as the bar shows
        assert np.isclose(hi, np.log10(control.max_spin.value()))  # field and bar agree exactly

        # Click near the bottom: the lower bound.
        target_lo = lo + 0.2 * (hi - lo)
        clicked = _click_color_bar(view._plot, bar, target_lo)
        assert np.isclose(bar.levels()[0], np.log10(max(round(10**clicked), 1)))
        assert bar.levels()[1] == hi

        # Field -> bar, in counts.
        control.max_spin.setValue(5.0)
        assert np.isclose(bar.levels()[1], np.log10(5.0))
        # Drag the upper handle -> bar and field.
        pixel = _color_bar_pixel(view._plot, bar)
        released = _drag_color_bar(view._plot, bar, np.log10(5.0), np.log10(4.0))
        counts = control.max_spin.value()
        assert counts == round(counts)  # whole counts
        assert abs(np.log10(counts) - released) <= pixel + np.log10(1 + 0.5 / counts)
        assert np.isclose(bar.levels()[1], np.log10(counts))
        control.max_spin.setValue(4.0)

        # Recompute (bin width): the user range is kept.
        kept = bar.levels()
        view._bin_width_spin.setValue(1.5)
        wait()
        assert np.allclose(bar.levels(), kept)
        assert np.isclose(control.max_spin.value(), 4.0)

        # Double-click: both back to auto.
        _click_color_bar(view._plot, bar, float(np.mean(bar.levels())), double=True)
        assert control.is_auto()
        assert control.min_spin.text() == "auto" and control.max_spin.text() == "auto"

        # Significance: one symmetric field.
        control.max_spin.setValue(3.0)
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("significance"))
        wait()
        assert control.is_auto()  # the mode switch reset the range
        assert control.half_width_spin.isVisibleTo(view) and not control.min_spin.isVisibleTo(view)
        lo, hi = bar.levels()
        assert np.isclose(lo, -hi)

        control.half_width_spin.setValue(20.0)
        assert np.allclose(bar.levels(), (-20.0, 20.0))
        _click_color_bar(view._plot, bar, 5.0)  # the nearer bound is +20: both go to +-5
        lo, hi = bar.levels()
        assert np.isclose(lo, -hi) and abs(hi - 5.0) < 0.5
        assert np.isclose(control.half_width_spin.value(), hi)
        pixel = _color_bar_pixel(view._plot, bar)
        # The lower handle, inwards (issue #121: the bar reaches only 5 % beyond the handles, so a drag
        # outwards is a few pixels; the scale follows on release, see test_color_bar_scale.py).
        released = _drag_color_bar(view._plot, bar, -hi, -hi / 2)
        lo, hi = bar.levels()
        assert lo == -hi and abs(hi - abs(released)) <= pixel + 0.005  # within a pixel
        assert control.half_width_spin.value() == hi
        control.half_width_spin.setValue(8.0)

        view._bin_width_spin.setValue(2.0)  # recompute keeps +-8
        wait()
        assert np.allclose(bar.levels(), (-8.0, 8.0))
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("raw"))
        wait()
        assert control.is_auto()
    finally:
        _close_widget(view)


def test_color_bar_pixel_positions_are_read_from_a_settled_plot_geometry(tmp_path):
    """Cause of the intermittent failure of the color bar mouse tests (issue #32): after a resize
    the Saxey plot squares its drawing area over several event-loop passes
    (`SquarePlotWidget._square_view_box`), so a pixel position read right away is not where the
    color bar ends up. A press computed from it lands beside the handle, on the axis, which takes
    the drag instead. `_color_bar_point` therefore settles first. The app is not affected: the
    geometry converges, and a user cannot press within those few passes."""
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.saxey_view import SaxeyView
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])
    epos_path = tmp_path / "saxey_settle.epos"
    make_epos_file(epos_path, [1, 2, 3] * 700, seed=0)
    dataset = Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=None)
    view = _showing(SaxeyView())
    try:
        view.resize(900, 800)
        view.show()
        view._mass_hi_spin.setValue(210.0)
        view._bin_width_spin.setValue(2.0)
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        plot, bar = view._plot, view._color_bar
        _settle_layout(plot, bar)
        level = float(sum(bar.levels()) / 2)

        view.resize(1000, 700)
        unsettled = _color_bar_point_now(plot, bar, level)
        assert unsettled != _color_bar_point(plot, bar, level)  # read at once, it is not final
        settled = _color_bar_point_now(plot, bar, level)
        QTest.qWait(300)  # nothing moves afterwards
        assert _color_bar_point_now(plot, bar, level) == settled
    finally:
        _close_widget(view)


def test_color_levels_control_symmetric_about_a_center_other_than_zero():
    """The coevaporation matrix's enrichment scale is symmetric about 1: a click or a field
    value moves both bounds, mirrored about 1."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._color_levels_common import (
        SYMMETRIC,
        ColorLevelsControl,
        RangeColorBarItem,
    )

    QApplication.instance() or QApplication([])
    bar = RangeColorBarItem(colorMapMenu=False)
    control = ColorLevelsControl(bar)
    try:
        control.set_scale(SYMMETRIC, center=1.0)
        control.set_auto_levels(0.4, 1.6)
        assert np.allclose(bar.levels(), (0.4, 1.6))
        control.click_at(1.25)
        assert np.allclose(bar.levels(), (0.75, 1.25))
        control.half_width_spin.setValue(0.1)
        assert np.allclose(bar.levels(), (0.9, 1.1))
        control.set_auto_levels(0.2, 1.3)  # recompute: kept
        assert np.allclose(bar.levels(), (0.9, 1.1))
        control.reset_to_auto()
        assert np.allclose(bar.levels(), (0.2, 1.8))  # auto: the larger deviation, symmetric
    finally:
        _close_color_levels_control(control)


def test_color_levels_control_linear_scale_takes_bounds_below_zero_and_gives_them_back_to_auto():
    """A linear scale (the field map's sequential colormaps) is in the quantity's own units and
    its bounds may be negative (log10 CSR); the field showing "auto" is its minimum."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._color_levels_common import (
        LINEAR,
        ColorLevelsControl,
        RangeColorBarItem,
    )

    QApplication.instance() or QApplication([])
    bar = RangeColorBarItem(colorMapMenu=False)
    control = ColorLevelsControl(bar)
    try:
        control.set_scale(LINEAR, unit="V/nm", decimals=3)
        control.set_auto_levels(-0.8, 0.4)
        assert np.allclose(bar.levels(), (-0.8, 0.4))
        assert control.min_spin.value() == control.min_spin.minimum()  # "auto"
        control.min_spin.setValue(-0.5)
        assert np.allclose(bar.levels(), (-0.5, 0.4)) and control.min_spin.value() == -0.5
        control.click_at(0.1)  # nearer to the upper bound
        assert np.allclose(bar.levels(), (-0.5, 0.1))
        control.set_auto_levels(-1.0, 0.9)  # recompute: user-set bounds kept
        assert np.allclose(bar.levels(), (-0.5, 0.1))
        control.reset_to_auto()
        assert np.allclose(bar.levels(), (-1.0, 0.9))
        assert control.min_spin.value() == control.min_spin.minimum()
    finally:
        _close_color_levels_control(control)


def test_a_field_value_beyond_the_shown_range_moves_the_handle_to_it():
    """Issue #45: the bar shows the data range extended by the ends set beyond it. A field value
    past the range shown so far used to leave its handle at the old bound (the bounds were
    updated after the levels), so handle and level disagreed. With "auto" now cutting off the
    few extreme bins, typing a larger value to see them is the normal case."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._color_levels_common import (
        SYMMETRIC,
        ColorLevelsControl,
        RangeColorBarItem,
    )

    QApplication.instance() or QApplication([])
    bar = RangeColorBarItem(colorMapMenu=False)
    control = ColorLevelsControl(bar)
    try:
        control.set_auto_levels(0.0, 0.6)  # log10 counts: up to 4 counts
        control.max_spin.setValue(5.0)  # beyond the range shown so far
        assert np.isclose(bar.levels()[1], np.log10(5.0))
        assert np.isclose(bar.handles[1].value(), np.log10(5.0))
        control.min_spin.setValue(1.0)
        control.max_spin.setValue(40.0)
        assert np.isclose(bar.handles[1].value(), np.log10(40.0)) and np.isclose(bar.handles[0].value(), 0.0)
        control.reset_to_auto()
        assert np.allclose([h.value() for h in bar.handles], (0.0, 0.6))

        control.set_scale(SYMMETRIC, center=0.0)
        control.set_auto_levels(-20.0, 20.0)
        control.half_width_spin.setValue(50.0)
        assert np.allclose([h.value() for h in bar.handles], (-50.0, 50.0))
        control.half_width_spin.setValue(5.0)  # and back inside
        assert np.allclose([h.value() for h in bar.handles], (-5.0, 5.0))
    finally:
        _close_color_levels_control(control)


@pytest.mark.parametrize(
    "module, class_name",
    [
        ("lime_apt.app.detector_view", "DeadTimeView"),
        ("lime_apt.app.correlations_view", "CorrelationsView"),
    ],
)
def test_other_2d_views_share_the_color_levels_control(module, class_name):
    """Dead time and Correlations use the same control: fields in counts, a user value
    kept by a new auto range (recompute), cleared by a reset."""
    import importlib

    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._color_levels_common import ColorLevelsControl

    QApplication.instance() or QApplication([])
    view = getattr(importlib.import_module(module), class_name)()
    try:
        control = view._color_levels
        assert isinstance(control, ColorLevelsControl) and control._bar is view._color_bar
        assert view.isAncestorOf(control.min_spin) and view.isAncestorOf(control.max_spin)
        control.set_auto_levels(0.0, 3.0)
        control.min_spin.setValue(10.0)
        assert np.allclose(view._color_bar.levels(), (1.0, 3.0))
        control.set_auto_levels(0.0, 4.0)
        assert np.allclose(view._color_bar.levels(), (1.0, 4.0))
        tooltip = view._color_bar.toolTip()
        assert "Drag a handle" in tooltip and "click" in tooltip and "double-click" in tooltip
        control.reset_to_auto()
        assert np.allclose(view._color_bar.levels(), (0.0, 4.0))
    finally:
        _close_widget(view)


def _drawn_axis_labels(axis):
    """The tick label strings `axis` actually draws at its current size and range."""
    from PySide6.QtGui import QImage, QPainter

    image = QImage(200, 800, QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    try:
        specs = axis.generateDrawSpecs(painter)
    finally:
        painter.end()
    return [text for _rect, _flags, text in specs[2]] if specs else []


@pytest.mark.parametrize(
    "module, class_name",
    [
        ("lime_apt.app.saxey_view", "SaxeyView"),
        ("lime_apt.app.detector_view", "DeadTimeView"),
        ("lime_apt.app.correlations_view", "CorrelationsView"),
    ],
)
def test_log_count_color_bars_are_labelled_in_counts(module, class_name):
    """Follow-up to #32: a log-count color bar is labelled in counts (1, 10, 100, 1k, with 2 and
    5 in between where there is room), titled "count (ions)" or "count (pairs)", and its fields take whole counts; the
    bar itself still works in log10."""
    import importlib

    import numpy as np
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    view = getattr(importlib.import_module(module), class_name)()
    try:
        view.resize(900, 800)
        view.show()
        bar, control = view._color_bar, view._color_levels
        control.set_auto_levels(0.0, 4.0)  # 1 to 10,000 counts
        app.processEvents()
        labels = _drawn_axis_labels(bar.axis)
        assert {"1", "10", "100", "1k", "10k"} <= set(labels), labels
        assert not any("." in label for label in labels), labels  # no log10 values like 2.5
        assert set(labels) <= {"1", "2", "5", "10", "20", "50", "100", "200", "500", "1k", "2k", "5k", "10k"}
        assert bar.getAxis("left").labelText.startswith("count (")
        assert control.max_spin.decimals() == 0 and control.min_spin.decimals() == 0

        control.set_auto_levels(0.0, 1.0)  # a single decade: room for 2 and 5
        app.processEvents()
        assert {"1", "2", "5", "10"} <= set(_drawn_axis_labels(bar.axis))
        control.max_spin.setValue(7.0)
        assert np.isclose(bar.levels()[1], np.log10(7.0))
    finally:
        _close_widget(view)


def test_symmetric_color_bars_keep_plain_numeric_labels():
    """The significance scale (symmetric) is not in counts: default numeric ticks, 2 decimals."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._color_levels_common import (
        LOG_COUNTS,
        SYMMETRIC,
        ColorLevelsControl,
        RangeColorBarItem,
    )

    QApplication.instance() or QApplication([])
    bar = RangeColorBarItem(colorMapMenu=False)
    control = ColorLevelsControl(bar)
    try:
        assert bar.axis._tickLevels is not None  # log counts by default
        control.set_scale(SYMMETRIC, center=0.0)
        assert bar.axis._tickLevels is None
        assert control.half_width_spin.decimals() == 2
        control.set_scale(LOG_COUNTS)
        assert bar.axis._tickLevels is not None
    finally:
        _close_color_levels_control(control)


def test_diverging_default_colormap_follows_the_theme_until_the_user_picks_one():
    """Follow-up to #32: Saxey "Significance" and the coevaporation matrix default to a
    dark-center diverging scale (berlin: blue - black - red) in the dark theme and RdBu_r in the
    light one, following a theme switch; a scale the user picked in the Saxey menu stays."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app import _plot_common
    from lime_apt.app.coevaporation_view import CoevaporationView
    from lime_apt.app.saxey_view import SaxeyView

    QApplication.instance() or QApplication([])
    assert _plot_common.get_theme() == _plot_common.DARK
    saxey = _showing(SaxeyView())
    coevaporation = CoevaporationView()
    try:
        combo = saxey._colormap_combo
        assert "berlin" in [combo.itemText(i) for i in range(combo.count())]
        saxey._mode_combo.setCurrentIndex(saxey._mode_combo.findData("significance"))

        def center_color(bar):
            return np.asarray(bar.colorMap().map([0.5], "byte"))[0][:3]

        assert combo.currentText() == "berlin"
        assert center_color(saxey._color_bar).max() < 60  # dark center
        assert center_color(coevaporation._matrix_color_bar).max() < 60

        _plot_common.set_theme(_plot_common.LIGHT)
        assert combo.currentText() == "RdBu_r"
        assert center_color(saxey._color_bar).min() > 200  # white center
        assert center_color(coevaporation._matrix_color_bar).min() > 200

        _plot_common.set_theme(_plot_common.DARK)
        assert combo.currentText() == "berlin"

        # A user's choice (`activated` fires only for one) stays through theme changes.
        combo.setCurrentText("PiYG")
        combo.activated.emit(combo.currentIndex())
        _plot_common.set_theme(_plot_common.LIGHT)
        assert combo.currentText() == "PiYG"
        _plot_common.set_theme(_plot_common.DARK)
        assert combo.currentText() == "PiYG"
    finally:
        _plot_common.set_theme(_plot_common.DARK)
        _close_widget(saxey)
        _close_widget(coevaporation)


def _prepare_color_bar_view(case):
    """(view, graphics view widget, color bar, control, data range) for one color-bar case,
    shown at a fixed size; the data range is set directly as the control's auto range."""
    import importlib

    module, class_name = {
        "saxey_raw": ("saxey_view", "SaxeyView"),
        "saxey_significance": ("saxey_view", "SaxeyView"),
        "dead_time": ("detector_view", "DeadTimeView"),
        "correlation_histogram": ("correlations_view", "CorrelationsView"),
        "coevaporation": ("coevaporation_view", "CoevaporationView"),
    }[case]
    view = getattr(importlib.import_module(f"lime_apt.app.{module}"), class_name)()
    if case == "coevaporation":
        view._content.setVisible(True)
        view._matrix_scroll.setVisible(True)  # the matrix lies in a scroll area (issue #58)
        view._matrix_plot.setVisible(True)
        widget, bar, control, data = view._matrix_plot, view._matrix_color_bar, view._matrix_color_levels, (-6.0, 6.0)
    else:
        if case == "saxey_significance":
            view._mode_combo.setCurrentIndex(view._mode_combo.findData("significance"))
        widget, bar, control = view._plot, view._color_bar, view._color_levels
        data = (-30.0, 30.0) if case == "saxey_significance" else (0.0, 4.0)
    show_at(view, 1000, 900)
    control.set_auto_levels(*data)
    return view, widget, bar, control, data


@pytest.mark.parametrize(
    "case", ["saxey_raw", "saxey_significance", "dead_time", "correlation_histogram", "coevaporation"]
)
def test_color_bar_handles_sit_at_the_bounds_and_follow_the_cursor(case):
    """Follow-up to #32, with real mouse events on the color bar of every 2D view: the two
    handles sit exactly at the current bounds (pressing there and dragging moves that bound),
    a drag sets the bound to the value under the release pixel (whole counts on a log-count
    scale; a symmetric scale moves both), and afterwards the bar's scale is exactly the bounds, the
    handles at the bar's frame margin from its ends (issue #121)."""
    import numpy as np
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._color_levels_common import SYMMETRIC

    app = QApplication.instance() or QApplication([])
    view, widget, bar, control, _data = _prepare_color_bar_view(case)
    try:
        for _ in range(5):
            app.processEvents()
        symmetric = control.scale()[0] == SYMMETRIC

        def assert_bar_matches_rule():
            # The handles follow a changed range when the plot has been painted (the transform of
            # the ViewBox's children is brought up to date in the paint), and under Wayland the
            # compositor decides when that happens: paint it here.
            app.processEvents()
            widget.grab()
            levels = bar.levels()
            expected = levels  # the scale is the bounds
            assert np.allclose(bar.display_range(), expected)
            margin = bar.margin_for_span(expected[1] - expected[0])
            assert np.allclose(bar.getViewBox().viewRange()[1], (expected[0] - margin, expected[1] + margin))
            view_lo, view_hi = bar.getViewBox().viewRange()[1]
            want = margin / (expected[1] - expected[0] + 2 * margin)
            assert abs((levels[0] - view_lo) / (view_hi - view_lo) - want) < 0.005
            assert abs((levels[1] - view_lo) / (view_hi - view_lo) - (1 - want)) < 0.005
            # The handles are drawn exactly at the bounds.
            assert [line.value() for line in bar.handles] == list(levels)
            for line, level in zip(bar.handles, levels):
                drawn_at = line.mapToScene(QPointF(0.0, 0.0)).y()
                assert abs(drawn_at - bar.getViewBox().mapViewToScene(QPointF(0.5, level)).y()) < 1.0

        assert_bar_matches_rule()
        lo, hi = bar.levels()

        if symmetric:
            # Grab the upper handle at +hi and pull it to half of that: both ends move.
            pixel = _color_bar_pixel(widget, bar)
            released = _drag_color_bar(widget, bar, hi, hi / 2)
            assert abs(released - hi / 2) <= pixel  # the cursor went where aimed
            lo, hi = bar.levels()
            assert lo == -hi and abs(hi - released) <= pixel + 0.005  # the bound followed it
            assert control.half_width_spin.value() == hi
            assert_bar_matches_rule()
            half = hi
            # Now the lower handle, at the new -half, inwards: both move, the scale follows.
            pixel = _color_bar_pixel(widget, bar)
            released = _drag_color_bar(widget, bar, -half, -half * 0.6)
            lo, hi = bar.levels()
            assert lo == -hi and abs(hi - abs(released)) <= pixel + 0.005
            assert hi < half
            assert_bar_matches_rule()
        else:
            # Upper handle from 10k counts (level 4) down to 1k: exactly the release value.
            pixel = _color_bar_pixel(widget, bar)
            released = _drag_color_bar(widget, bar, hi, 3.0)
            assert abs(released - 3.0) <= pixel
            counts = control.max_spin.value()
            assert counts == round(counts)
            assert abs(np.log10(counts) - released) <= pixel + np.log10(1 + 0.5 / counts)
            assert np.isclose(bar.levels()[1], np.log10(counts))
            assert bar.levels()[0] == lo
            assert_bar_matches_rule()
            # Lower handle, from 1 count (level 0) up to 100.
            pixel = _color_bar_pixel(widget, bar)
            released = _drag_color_bar(widget, bar, lo, 2.0)
            counts = control.min_spin.value()
            assert abs(np.log10(counts) - released) <= pixel + np.log10(1 + 0.5 / counts)
            assert np.isclose(bar.levels()[0], np.log10(counts))
            assert_bar_matches_rule()
            # A narrow range: the bar shows exactly it, not the data's range.
            control.min_spin.setValue(100.0)
            control.max_spin.setValue(1000.0)
            assert bar.display_range()[0] > 1.5 and bar.display_range()[1] < 3.5
            assert_bar_matches_rule()
            # A click on the bar, nearer the upper handle, moves it there; the scale follows.
            clicked = _click_color_bar(widget, bar, 2.8)
            assert np.isclose(bar.levels()[1], np.log10(round(10**clicked)))
            assert bar.levels()[1] < 3.0
            assert_bar_matches_rule()
    finally:
        _close_widget(view)


def test_views_share_one_pair_table_per_dataset(tmp_path):
    """Issue #44: the Saxey, dead-time and pair correlation views all need the within-event
    pairs (`event_pairs`, 8 bytes per pair). The dataset holds them once, for whichever view
    needs them first; the others take the same arrays instead of computing and keeping their
    own copy. Loading another dataset starts from an empty cache."""
    import time

    from PySide6.QtWidgets import QApplication

    from lime_apt.app.detector_view import DeadTimeView, PairCorrelationView
    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.saxey_view import SaxeyView
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])
    epos_path = tmp_path / "shared_pairs.epos"
    make_epos_file(epos_path, [1, 2, 3, 2, 4, 1, 2] * 100, seed=0)
    dataset = Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=None)
    other = Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=None)

    def wait(view):
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            app.processEvents()
            worker = view._worker
            if worker is not None and not worker.isRunning() and view._pairs is not None:
                app.processEvents()
                return
            time.sleep(0.01)
        raise AssertionError("worker did not finish")

    saxey, dead_time, pair_correlation = _showing(SaxeyView()), _showing(DeadTimeView()), _showing(PairCorrelationView())
    try:
        assert dataset.pairs is None
        saxey.set_dataset(dataset)
        wait(saxey)
        assert dataset.pairs is not None and saxey._pairs is dataset.pairs

        # The other views find the pairs already there: no `event_pairs` of their own.
        dead_time.set_dataset(dataset)
        pair_correlation.set_dataset(dataset)
        assert dead_time._pairs is dataset.pairs
        assert pair_correlation._pairs is dataset.pairs
        wait(dead_time)
        wait(pair_correlation)
        assert dead_time._pairs[0] is saxey._pairs[0] and pair_correlation._pairs[1] is saxey._pairs[1]

        # Another dataset does not see them.
        dead_time.set_dataset(other)
        assert dead_time._pairs is None
        wait(dead_time)
        assert dead_time._pairs is other.pairs and other.pairs is not dataset.pairs
    finally:
        for view in (saxey, dead_time, pair_correlation):
            _close_widget(view)


def _saxey_significance_result(n=100, seed=0):
    """A significance image: a broad +-20 background and five extreme bins (+-1000)."""
    import numpy as np

    from lime_apt.analysis.correlation import SaxeyCorrelationSignificance

    rng = np.random.default_rng(seed)
    significance = rng.uniform(-20.0, 20.0, size=(n, n))
    flat = significance.reshape(-1)
    flat[rng.choice(flat.size, 5, replace=False)] = [1000.0, -1000.0, 900.0, -800.0, 700.0]
    significance[:, :3] = np.nan  # bins without data
    zeros = np.zeros((n, n))
    return SaxeyCorrelationSignificance(
        edges=np.linspace(0.0, 100.0, n + 1),
        real_hist=zeros.astype(np.float32),
        control_hist=zeros,
        excess=zeros,
        significance=significance,
        n_events_without_partner=0,
        n_pairs_excluded=0,
    )


def test_saxey_significance_auto_range_ignores_a_few_extreme_bins_and_double_click_restores_it():
    """Issue #45: "auto" of the significance scale is the 99.5 % point of |sigma|, not the
    maximum. Five bins at +-1000 over a +-20 background must not set the scale; empty (NaN) bins
    do not count; a double-click on the bar returns to the same limit."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.saxey_view import SaxeyView

    QApplication.instance() or QApplication([])
    result = _saxey_significance_result()
    view = _showing(SaxeyView())
    try:
        view.resize(900, 800)
        view.show()
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("significance"))  # no dataset: no recompute
        view._show_significance(result)
        control, bar = view._color_levels, view._color_bar
        lo, hi = bar.levels()
        assert control.is_auto() and np.isclose(lo, -hi)
        assert 15.0 < hi < 21.0, hi  # the background, not 1000
        first = (lo, hi)

        control.half_width_spin.setValue(5.0)
        assert not control.is_auto() and np.allclose(bar.levels(), (-5.0, 5.0))
        _click_color_bar(view._plot, bar, float(np.mean(bar.levels())), double=True)
        assert control.is_auto()
        assert np.allclose(bar.levels(), first)
        view._show_significance(result)  # a recompute lands on the same limit
        assert np.allclose(bar.levels(), first)
    finally:
        _close_widget(view)


@pytest.mark.parametrize("view_kind", ["saxey_raw", "dead_time", "correlation_histogram"])
def test_count_views_auto_range_ignores_a_few_hot_bins(view_kind):
    """Issue #45: the log-count views take "auto" from the 0.5 % and 99.5 % points of
    log10(counts) over the bins with counts, not from the minimum and maximum. Five bins with a
    million counts over a bulk of 1-100 counts leave the upper end near 2, not 6; empty bins
    (count 0, no log) do not count."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    rng = np.random.default_rng(0)
    counts = rng.integers(1, 101, size=(100, 100)).astype(np.float64)
    counts[:, :30] = 0.0  # empty bins
    occupied_at = np.flatnonzero(counts.reshape(-1) > 0)
    counts.reshape(-1)[rng.choice(occupied_at, 5, replace=False)] = 1_000_000.0
    edges = np.linspace(0.0, 10.0, 101)

    if view_kind == "saxey_raw":
        from lime_apt.analysis.correlation import SaxeyHistogram
        from lime_apt.app.saxey_view import SaxeyView

        view = _showing(SaxeyView())
        show = lambda: view._show_raw(SaxeyHistogram(counts=counts.astype(np.float32), edges=edges))
    elif view_kind == "dead_time":
        from lime_apt.analysis.detector import DeadTimeHistogram
        from lime_apt.app.detector_view import DeadTimeView

        view = _showing(DeadTimeView())
        view._pairs = (np.zeros(1, np.int32), np.zeros(1, np.int32))
        result = DeadTimeHistogram(distance_edges=edges, tof_edges=edges, counts=counts)
        show = lambda: view._on_result(result, *view._pairs)
    else:
        from lime_apt.analysis.correlation import CorrelationHistogram
        from lime_apt.app.correlations_view import CorrelationsView

        view = CorrelationsView()
        show = lambda: view._show_histogram(
            CorrelationHistogram(a_edges=edges, b_edges=edges, counts=counts)
        )
    try:
        show()
        lo, hi = view._color_bar.levels()
        occupied = np.log10(counts[counts > 0])
        assert np.isclose(hi, np.percentile(occupied, 99.5, method="higher"))
        assert np.isclose(lo, np.percentile(occupied, 0.5, method="lower"))
        assert hi < 2.1 and lo < 0.1, (lo, hi)  # bulk 1..100 counts, not 1e6
        assert view._color_levels.is_auto()
    finally:
        _close_widget(view)


# --- Result cache of the Saxey and pair correlation views (issue #46) -------------------------


def _count_calls(monkeypatch, module, *names, gates=None):
    """Wrap `module.<name>` so that every call is counted; returns `{name: [kwargs, ...]}`.

    With `gates` (a list of `threading.Event`, one per call in call order) a call waits for its
    gate before computing -- a computation that stays "running" until the test lets it go."""
    import threading

    calls = {name: [] for name in names}
    lock = threading.Lock()
    for name in names:
        original = getattr(module, name)

        def wrapper(*args, _original=original, _name=name, **kwargs):
            with lock:
                index = len(calls[_name])
                calls[_name].append(kwargs)
            if gates is not None and index < len(gates):
                assert gates[index].wait(30.0), "the test never released this computation"
            return _original(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)
    return calls


def _wait_until_idle(app, view, timeout=30.0):
    """Process events until the view has no computation running or queued."""
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if view._running is None and view._queued is None:
            app.processEvents()
            return
        time.sleep(0.01)
    raise AssertionError("the view is still computing")


def _saxey_cache_setup(tmp_path, name="saxey_cache"):
    """A dataset with one four-fold event among doubles (so the significance excludes one event)
    and the Saxey view at 0-210 Da, 2 Da bins; returns (app, dataset, view)."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.saxey_view import SaxeyView
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])
    epos_path = tmp_path / f"{name}.epos"
    make_epos_file(epos_path, [1, 2] * 500 + [4], seed=0)
    dataset = Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=None)
    view = _showing(SaxeyView())
    view._mass_hi_spin.setValue(210.0)
    view._bin_width_spin.setValue(2.0)
    return app, dataset, view


def _select_saxey_mode(view, mode):
    view._mode_combo.setCurrentIndex(view._mode_combo.findData(mode))


def test_saxey_view_computes_each_setting_once_when_switching_back_and_forth(tmp_path, monkeypatch):
    """Issue #46: raw -> significance -> raw -> significance computes two histograms in all, and
    a setting computed before is not computed again after another was chosen in between. The
    control's window, mixes and seed reach the computation explicitly."""
    from lime_apt.app import saxey_view
    from lime_apt.core.pairs import CONTROL_MIXES

    app, dataset, view = _saxey_cache_setup(tmp_path)
    calls = _count_calls(monkeypatch, saxey_view, "saxey_histogram", "saxey_correlation_significance")
    try:
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        _select_saxey_mode(view, "significance")
        _wait_until_idle(app, view)
        assert (len(calls["saxey_histogram"]), len(calls["saxey_correlation_significance"])) == (1, 1)
        first_call = dict(calls["saxey_correlation_significance"][0])
        assert first_call.pop("cancel") is not None  # the worker's cancel flag, not a setting
        assert first_call == {
            "bin_width": 2.0, "mass_range": (0.0, 210.0), "window": 100, "mixes": CONTROL_MIXES, "seed": 0,
        }

        _select_saxey_mode(view, "raw")
        assert view._running is None  # nothing was started: the image came from the cache
        _select_saxey_mode(view, "significance")
        assert view._running is None
        _wait_until_idle(app, view)
        assert (len(calls["saxey_histogram"]), len(calls["saxey_correlation_significance"])) == (1, 1)
        assert len(dataset.results) == 2

        # A different binning is a new setting; the first one is still there.
        view._bin_width_spin.setValue(1.5)
        _wait_until_idle(app, view)
        assert len(calls["saxey_correlation_significance"]) == 2
        view._bin_width_spin.setValue(2.0)
        assert view._running is None
        view._mass_hi_spin.setValue(200.0)  # and so is a different mass range
        _wait_until_idle(app, view)
        assert len(calls["saxey_correlation_significance"]) == 3
        view._mass_hi_spin.setValue(210.0)
        _select_saxey_mode(view, "raw")
        _select_saxey_mode(view, "significance")
        _wait_until_idle(app, view)
        assert (len(calls["saxey_histogram"]), len(calls["saxey_correlation_significance"])) == (1, 3)
    finally:
        _close_widget(view)


def test_saxey_view_shows_the_same_image_and_exclusion_note_after_switching_back(tmp_path):
    """Issue #46: what the view shows for a setting is the same when it comes from the cache:
    the image, its scale and the "... had no partner ..." line."""
    import numpy as np

    app, dataset, view = _saxey_cache_setup(tmp_path)

    def shown():
        image = np.array(view._image.image, copy=True)
        return (
            image, view._color_bar.levels(), np.array(view._last_edges),
            view._exclusion_label.isHidden(),
            "" if view._exclusion_label.isHidden() else view._exclusion_label.text(),  # a hidden one's text is stale
            view._color_levels.half_width_spin.text(), view._color_levels.min_spin.text(),
        )

    def assert_same(first, second):
        assert np.array_equal(first[0], second[0], equal_nan=True)
        assert first[1] == second[1] and np.array_equal(first[2], second[2])
        assert first[3:] == second[3:]

    try:
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        raw_first = shown()
        _select_saxey_mode(view, "significance")
        _wait_until_idle(app, view)
        significance_first = shown()
        assert not significance_first[3]
        assert significance_first[4].startswith("1 multiple event (6 ion pairs) had")

        _select_saxey_mode(view, "raw")
        assert_same(raw_first, shown())
        assert view._exclusion_label.isHidden()
        _select_saxey_mode(view, "significance")
        assert_same(significance_first, shown())
        assert view._running is None
        # The cache keeps what is displayed of a significance result, not the three other
        # histograms of the same size.
        [entry] = [dataset.results.get(key) for key in list(dataset.results.keys()) if key[1] == "significance"]
        assert entry.real_hist.size == entry.control_hist.size == entry.excess.size == 0
    finally:
        _close_widget(view)


def test_display_changes_do_not_start_a_saxey_computation(tmp_path, monkeypatch):
    """Issue #46: color scale, color limits, the theme, the range bands and the zoom are display
    only: they compute nothing, and the species ranges (which only draw the bands) leave the
    cache alone."""
    from lime_apt.app import saxey_view
    from lime_apt.app._plot_common import LIGHT
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    app, _dataset, view = _saxey_cache_setup(tmp_path)
    rrng_path = tmp_path / "cache.rrng"
    rrng_path.write_text(
        "[Ions]\nNumber=1\nIon1=Fe\n[Ranges]\nNumber=1\nRange1=54.0000 55.0000 Vol:0.01669 Fe:1 Color:00FFFF\n"
    )
    dataset = Dataset(name="c", epos=read_epos(tmp_path / "saxey_cache.epos"), ranges=read_rrng(rrng_path))
    calls = _count_calls(monkeypatch, saxey_view, "saxey_histogram", "saxey_correlation_significance")
    try:
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        _select_saxey_mode(view, "significance")
        _wait_until_idle(app, view)
        before = (len(calls["saxey_histogram"]), len(calls["saxey_correlation_significance"]))
        cached = dataset.results.keys()

        combo = view._colormap_combo
        combo.setCurrentIndex((combo.currentIndex() + 1) % combo.count())
        view._color_levels.half_width_spin.setValue(3.0)
        view._color_levels.reset_to_auto()
        view._range_bands_checkbox.setChecked(True)
        view._reset_zoom()
        _with_theme(LIGHT, lambda: app.processEvents())
        dataset.disabled_species = {"Fe"}
        view.refresh_species_selection()
        app.processEvents()

        assert view._running is None and view._queued is None
        assert (len(calls["saxey_histogram"]), len(calls["saxey_correlation_significance"])) == before
        assert dataset.results.keys() == cached
    finally:
        _close_widget(view)


def test_result_cache_evicts_the_oldest_entry_at_the_byte_limit_and_skips_an_oversized_one(tmp_path, monkeypatch):
    """Issue #46: with a small limit the least recently used result is dropped (and computed
    again when chosen again); a result above the limit is displayed but not stored."""
    from lime_apt.app import saxey_view

    app, dataset, view = _saxey_cache_setup(tmp_path)
    calls = _count_calls(monkeypatch, saxey_view, "saxey_histogram")
    try:
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        one = dataset.results.nbytes
        assert 0 < one and len(dataset.results) == 1
        dataset.results.limit_bytes = int(1.5 * one)  # room for one such entry, not two

        view._mass_hi_spin.setValue(200.0)  # a second setting, almost as large
        _wait_until_idle(app, view)
        assert len(dataset.results) == 1 and len(calls["saxey_histogram"]) == 2
        view._mass_hi_spin.setValue(210.0)  # the first one was evicted: computed again
        _wait_until_idle(app, view)
        assert len(calls["saxey_histogram"]) == 3 and len(dataset.results) == 1

        dataset.results.limit_bytes = 1000  # nothing fits
        dataset.results.clear()
        view._bin_width_spin.setValue(1.5)
        _wait_until_idle(app, view)
        assert len(dataset.results) == 0
        assert view._last_edges is not None and len(view._last_edges) == 141  # shown all the same
    finally:
        _close_widget(view)


def test_a_reloaded_dataset_starts_with_an_empty_cache_and_closing_one_clears_it(tmp_path, monkeypatch):
    """Issue #46: the cache belongs to the `Dataset` object. A dataset loaded again is a new one:
    nothing of the old one is shown for it. Removing a dataset from the window clears its cache."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app import saxey_view
    from lime_apt.app._result_cache import ResultCache
    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.main_window import MainWindow
    from lime_apt.io.epos import read_epos

    app, dataset, view = _saxey_cache_setup(tmp_path)
    calls = _count_calls(monkeypatch, saxey_view, "saxey_histogram")
    try:
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        assert len(dataset.results) == 1 and len(calls["saxey_histogram"]) == 1

        reloaded = Dataset(name=dataset.name, epos=read_epos(tmp_path / "saxey_cache.epos"), ranges=None)
        assert len(reloaded.results) == 0 and reloaded.results is not dataset.results
        view.set_dataset(reloaded)
        _wait_until_idle(app, view)
        assert len(calls["saxey_histogram"]) == 2 and len(reloaded.results) == 1
    finally:
        _close_widget(view)

    QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        stub = _populate_stub_dataset(window, "a")
        stub.results = ResultCache()
        stub.results.put(("saxey", "raw"), dataset.results.get(dataset.results.keys()[0]))
        assert len(stub.results) == 1
        window._remove_dataset(0)
        assert len(stub.results) == 0
    finally:
        _close_widget(window)


def test_saxey_setting_already_running_is_not_computed_twice_and_a_stale_result_is_only_cached(tmp_path, monkeypatch):
    """Issue #46: choosing the setting that is being computed starts nothing new and shows that
    result when it arrives. A result whose setting is no longer the chosen one does not replace
    the display, but is cached: choosing it later shows it at once."""
    import threading

    from lime_apt.app import saxey_view

    app, dataset, view = _saxey_cache_setup(tmp_path)
    gates = [threading.Event(), threading.Event()]  # the first two significance computations wait
    calls = _count_calls(monkeypatch, saxey_view, "saxey_correlation_significance", gates=gates)
    shown = []
    original_show = view._show_result
    view._show_result = lambda key, result: (shown.append(key), original_show(key, result))[1]
    try:
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        raw_key = shown[-1]

        # (1) A doubled request while the significance is running: one computation.
        _select_saxey_mode(view, "significance")
        assert view._running is not None
        _select_saxey_mode(view, "raw")  # cached: shown at once, the running one continues
        assert shown[-1] == raw_key
        _select_saxey_mode(view, "significance")  # the running setting again
        assert view._queued is None
        gates[0].set()
        _wait_until_idle(app, view)
        assert len(calls["saxey_correlation_significance"]) == 1
        significance_key = shown[-1]
        assert significance_key[1] == "significance"

        # (2) A stale result: the setting changes while the second computation is running.
        view._bin_width_spin.setValue(1.5)
        assert view._running is not None
        view._mass_hi_spin.setValue(200.0)  # chosen meanwhile; queued
        assert view._queued is not None
        gates[1].set()
        _wait_until_idle(app, view)
        assert len(calls["saxey_correlation_significance"]) == 3
        stale_key = ("saxey", "significance", 1.5, (0.0, 210.0), 100, 10, 0)
        assert stale_key in dataset.results  # cached ...
        assert stale_key not in shown  # ... but never displayed
        assert shown[-1] == ("saxey", "significance", 1.5, (0.0, 200.0), 100, 10, 0)

        view._mass_hi_spin.setValue(210.0)  # back to the stale one: at once, nothing computed
        assert view._running is None and shown[-1] == stale_key
        assert len(calls["saxey_correlation_significance"]) == 3
    finally:
        _close_widget(view)


def _pair_cache_setup(tmp_path):
    """Pair correlation view on a small dataset with single and multi-hit events, at the app's
    default bin width; returns (app, dataset, view)."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.detector_view import PairCorrelationView
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])
    rng = np.random.default_rng(0)
    epos_path = tmp_path / "pair_cache.epos"
    make_epos_file(epos_path, rng.choice([1, 1, 2, 3], size=3000).tolist(), seed=0)
    dataset = Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=None)
    view = _showing(PairCorrelationView())
    return app, dataset, view


def test_pair_correlation_view_computes_each_setting_once_and_shows_the_same_after_switching_back(
    tmp_path, monkeypatch
):
    """Issue #46 for both modes of the pair correlation view: g(r) -> multiples vs. successive
    singles -> g(r) -> ... computes each once, with the same plot data and exclusion note; the
    parameter, the multiplicity range and the bin width are settings of their own; the y range,
    log axis and zoom are not."""
    import numpy as np

    from lime_apt.app import detector_view
    from lime_apt.core.pairs import CONTROL_MIXES

    app, dataset, view = _pair_cache_setup(tmp_path)
    calls = _count_calls(monkeypatch, detector_view, "pair_correlation", "multiples_vs_successive_singles")

    def count():
        return (len(calls["pair_correlation"]), len(calls["multiples_vs_successive_singles"]))

    def select(mode):
        view._mode_combo.setCurrentIndex(view._mode_combo.findData(mode))

    def shown():
        curves = (view._curve, view._multiple_curve, view._single_curve)
        return (
            [np.array(item.getData()[1], dtype=float, copy=True) for item in curves],
            view._exclusion_label.isHidden(),
            "" if view._exclusion_label.isHidden() else view._exclusion_label.text(),
            # the legend is only shown for successive singles; in the other mode its text is stale
            (view._legend.getLabel(view._multiple_curve).text, view._legend.getLabel(view._single_curve).text)
            if view._current_mode() == "successive_singles" else None,
        )

    def assert_same(first, second):
        assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(first[0], second[0], strict=True))
        assert first[1:] == second[1:]

    try:
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        first_g = shown()
        assert calls["pair_correlation"][0]["window"] == 100
        assert calls["pair_correlation"][0]["mixes"] == CONTROL_MIXES and calls["pair_correlation"][0]["seed"] == 0
        select("successive_singles")
        _wait_until_idle(app, view)
        first_singles = shown()
        assert count() == (1, 1)

        select("event_mixing")
        assert view._running is None
        assert_same(first_g, shown())
        select("successive_singles")
        assert view._running is None
        assert_same(first_singles, shown())
        assert count() == (1, 1)

        # Other settings: the parameter of each mode, the multiplicity range.
        view._parameter_spin.setValue(3)  # max. pulse gap
        _wait_until_idle(app, view)
        assert count() == (1, 2)
        select("event_mixing")
        view._parameter_spin.setValue(50)  # window
        _wait_until_idle(app, view)
        assert count() == (2, 2)
        view._multiplicity.min_spin.setValue(3)
        _wait_until_idle(app, view)
        assert count() == (3, 2)
        view._multiplicity.min_spin.setValue(2)
        view._parameter_spin.setValue(100)  # both back: cached
        assert view._running is None
        assert count() == (3, 2)

        # Display only: log axis, y range, zoom.
        view._log_checkbox.setChecked(not view._log_checkbox.isChecked())
        view._y_max_spin.setValue(5.0)
        view._reset_zoom_button.click()
        app.processEvents()
        assert view._running is None and count() == (3, 2)
    finally:
        _close_widget(view)


def test_pair_correlation_view_setting_already_running_is_not_computed_twice(tmp_path, monkeypatch):
    """Issue #46: the same for the pair correlation view."""
    import threading

    from lime_apt.app import detector_view

    app, dataset, view = _pair_cache_setup(tmp_path)
    gate = threading.Event()
    calls = _count_calls(monkeypatch, detector_view, "multiples_vs_successive_singles", gates=[gate])
    shown = []
    original_show = view._show_result
    view._show_result = lambda key, result: (shown.append(key), original_show(key, result))[1]
    try:
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        g_key = shown[-1]
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("successive_singles"))
        assert view._running is not None
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("event_mixing"))  # cached
        assert shown[-1] == g_key
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("successive_singles"))  # running one
        assert view._queued is None
        gate.set()
        _wait_until_idle(app, view)
        assert len(calls["multiples_vs_successive_singles"]) == 1
        assert shown[-1][1] == "successive_singles"
    finally:
        _close_widget(view)


def test_cache_keys_are_the_settings_that_reach_the_computation():
    """Issue #46: what enters a result -- and nothing of the display -- is in its key."""
    from lime_apt.app.detector_view import PairCorrelationRequest
    from lime_apt.app.saxey_view import SaxeyRequest

    base = SaxeyRequest("significance", 0.5, (0.0, 500.0))
    for other in (
        SaxeyRequest("significance", 0.25, (0.0, 500.0)),
        SaxeyRequest("significance", 0.5, (0.0, 400.0)),
        SaxeyRequest("significance", 0.5, (10.0, 500.0)),
        SaxeyRequest("significance", 0.5, (0.0, 500.0), window=50),
        SaxeyRequest("significance", 0.5, (0.0, 500.0), mixes=5),
        SaxeyRequest("significance", 0.5, (0.0, 500.0), seed=1),
        SaxeyRequest("raw", 0.5, (0.0, 500.0)),
    ):
        assert other.key != base.key
    raw = SaxeyRequest("raw", 0.5, (0.0, 500.0))
    # The raw histogram has no control: its window, mixes and seed are not part of its key.
    assert SaxeyRequest("raw", 0.5, (0.0, 500.0), window=7, mixes=1, seed=9).key == raw.key

    g = PairCorrelationRequest("event_mixing", 100, 1.0, None)
    for other in (
        PairCorrelationRequest("event_mixing", 50, 1.0, None),
        PairCorrelationRequest("event_mixing", 100, 0.5, None),
        PairCorrelationRequest("event_mixing", 100, 1.0, (2, 3)),
        PairCorrelationRequest("event_mixing", 100, 1.0, None, mixes=3),
        PairCorrelationRequest("event_mixing", 100, 1.0, None, seed=2),
        PairCorrelationRequest("successive_singles", 100, 1.0, None),
    ):
        assert other.key != g.key
    singles = PairCorrelationRequest("successive_singles", 1, 1.0, None)
    assert PairCorrelationRequest("successive_singles", 1, 1.0, None, mixes=3, seed=2).key == singles.key


# --- Hint while the shown image is not the chosen setting's (issue #46) ----------------------


def _hint(view):
    """(active, text) of the view's `StaleResultHint`."""
    hint = view._stale_hint
    return (hint.active, hint.text())


def test_saxey_view_says_so_while_the_shown_image_is_not_the_chosen_setting(tmp_path, monkeypatch):
    """Issue #46: the controls stay usable during a computation, so for its duration they show a
    setting whose image is not on display yet. The hint is up exactly then -- not once the result
    is shown, not for a setting answered from the cache -- and says "previous result" only while
    an image is still shown (a new dataset starts without one)."""
    import threading

    from lime_apt.app import saxey_view
    from lime_apt.app._stale_hint import COMPUTING_PREVIOUS_TEXT, COMPUTING_TEXT
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    app, dataset, view = _saxey_cache_setup(tmp_path)
    raw_gates = [threading.Event(), threading.Event()]
    sig_gates = [threading.Event(), threading.Event()]
    _count_calls(monkeypatch, saxey_view, "saxey_histogram", gates=raw_gates)
    _count_calls(monkeypatch, saxey_view, "saxey_correlation_significance", gates=sig_gates)
    try:
        # Nothing shown yet: the first computation says only "Computing...".
        view.set_dataset(dataset)
        assert _hint(view) == (True, COMPUTING_TEXT)
        raw_gates[0].set()
        _wait_until_idle(app, view)
        assert not _hint(view)[0]

        # A parameter changed while computing: the hint is up until the result is shown.
        _select_saxey_mode(view, "significance")
        assert _hint(view) == (True, COMPUTING_PREVIOUS_TEXT)
        sig_gates[0].set()
        _wait_until_idle(app, view)
        assert not _hint(view)[0]

        # A cache hit while another computation runs: nothing stale is shown, so no hint; the
        # running computation's setting chosen again brings it back.
        view._bin_width_spin.setValue(1.5)
        assert _hint(view)[0]
        view._bin_width_spin.setValue(2.0)  # cached
        assert not _hint(view)[0]
        view._bin_width_spin.setValue(1.5)  # the running one
        assert _hint(view) == (True, COMPUTING_PREVIOUS_TEXT)
        sig_gates[1].set()
        _wait_until_idle(app, view)
        assert not _hint(view)[0]
        view._bin_width_spin.setValue(2.0)
        _select_saxey_mode(view, "raw")
        assert view._running is None and not _hint(view)[0]  # both from the cache

        # Another dataset: nothing of the old one stays on display, the hint says only "Computing...".
        other = Dataset(name="other", epos=read_epos(tmp_path / "saxey_cache.epos"), ranges=None)
        view.set_dataset(other)
        assert view._image.image is None
        assert _hint(view) == (True, COMPUTING_TEXT)
        raw_gates[1].set()
        _wait_until_idle(app, view)
        assert not _hint(view)[0]
    finally:
        for gate in raw_gates + sig_gates:
            gate.set()
        _close_widget(view)


def test_pair_correlation_view_says_so_while_the_shown_image_is_not_the_chosen_setting(
    tmp_path, monkeypatch
):
    """Issue #46: the same hint, same wording, in the pair correlation view."""
    import threading

    from lime_apt.app import detector_view
    from lime_apt.app._stale_hint import COMPUTING_PREVIOUS_TEXT, COMPUTING_TEXT

    app, dataset, view = _pair_cache_setup(tmp_path)
    gates = [threading.Event()]
    _count_calls(monkeypatch, detector_view, "multiples_vs_successive_singles", gates=gates)
    try:
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        assert not _hint(view)[0]

        view._mode_combo.setCurrentIndex(view._mode_combo.findData("successive_singles"))
        assert _hint(view) == (True, COMPUTING_PREVIOUS_TEXT)
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("event_mixing"))  # cached
        assert not _hint(view)[0]
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("successive_singles"))
        assert _hint(view)[0]
        gates[0].set()
        _wait_until_idle(app, view)
        assert not _hint(view)[0]
        assert COMPUTING_TEXT != COMPUTING_PREVIOUS_TEXT
    finally:
        gates[0].set()
        _close_widget(view)


def test_a_result_finishing_after_a_dataset_change_reaches_neither_display_nor_the_new_cache(
    tmp_path, monkeypatch
):
    """Issue #46: the view is given another dataset while a computation for the first one runs.
    That result belongs to the first dataset: it must not be displayed, and must not land in the
    second dataset's cache (the keys do not contain the dataset, so only the cache itself keeps
    them apart). The second dataset gets its own computation for the same setting, shown when it
    is done, and it is the second dataset's result, not the first one's."""
    import threading

    import numpy as np

    from lime_apt.analysis.correlation import saxey_correlation_significance
    from lime_apt.app import saxey_view
    from lime_apt.app.load_worker import Dataset
    from lime_apt.core.pairs import event_pairs
    from lime_apt.io.epos import read_epos

    app, first, view = _saxey_cache_setup(tmp_path, "first")
    second_path = tmp_path / "second.epos"
    make_epos_file(second_path, [1, 2, 3] * 300, seed=1)
    second = Dataset(name=second_path.name, epos=read_epos(second_path), ranges=None)

    def expected(dataset):
        epos = dataset.epos
        i, j = event_pairs(epos.mult, epos.event)
        return saxey_correlation_significance(
            epos.m_n, epos.event, i, j, bin_width=2.0, mass_range=(0.0, 210.0)
        ).significance

    gate = threading.Event()
    calls = _count_calls(monkeypatch, saxey_view, "saxey_correlation_significance", gates=[gate])
    try:
        _select_saxey_mode(view, "significance")
        view.set_dataset(first)
        assert view._running is not None  # the first dataset's computation, held at its gate
        view.set_dataset(second)  # same setting, other dataset: not the running computation
        assert view._queued is not None
        gate.set()
        _wait_until_idle(app, view)

        key = ("saxey", "significance", 2.0, (0.0, 210.0), 100, 10, 0)
        assert len(calls["saxey_correlation_significance"]) == 2  # one for each dataset
        want_first, want_second = expected(first), expected(second)
        assert not np.array_equal(want_first, want_second, equal_nan=True)  # distinguishable
        assert np.array_equal(first.results.get(key).significance, want_first, equal_nan=True)
        assert np.array_equal(second.results.get(key).significance, want_second, equal_nan=True)
        assert len(first.results) == 1 and len(second.results) == 1
        assert np.array_equal(view._image.image, want_second, equal_nan=True)  # on display
    finally:
        gate.set()
        _close_widget(view)


# --- The presentation follows the image on display, not the controls (issue #46) -------------


def _saxey_presentation(view):
    """Everything about how the Saxey image on display is presented: scale kind, levels, colormap,
    bar label, the "Color scale" field, explanation and exclusion line."""
    import numpy as np

    return {
        "scale": view._color_levels.scale(),
        "levels": tuple(round(v, 9) for v in view._color_bar.levels()),
        "colormap": np.asarray(view._color_bar.colorMap().getLookupTable(0.0, 1.0, 16)).tobytes(),
        "bar_label": view._color_bar.getAxis("left").labelText,
        "colormap_field": (not view._colormap_combo.isHidden(), not view._colormap_label.isHidden()),
        "explanation": view._explanation_label._summary,
        "exclusion": (not view._exclusion_label.isHidden(), view._exclusion_label.text()),
    }


def test_saxey_presentation_stays_that_of_the_image_on_display_until_the_new_result_is_shown(
    tmp_path, monkeypatch
):
    """Issue #46: while the result of another mode is computed, the controls show the chosen
    mode but color scale, levels, bar label, "Color scale" field, explanation and exclusion line
    stay those of the image on display; they switch with the new result, and at once for a cache
    hit. Both directions (raw -> significance and back)."""
    import threading

    from lime_apt.app import saxey_view

    app, dataset, view = _saxey_cache_setup(tmp_path)
    raw_gates = [threading.Event(), threading.Event()]
    sig_gates = [threading.Event()]
    raw_gates[0].set()
    _count_calls(monkeypatch, saxey_view, "saxey_histogram", gates=raw_gates)
    _count_calls(monkeypatch, saxey_view, "saxey_correlation_significance", gates=sig_gates)
    try:
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        raw = _saxey_presentation(view)
        assert raw["scale"][0] == "log_counts" and raw["bar_label"] == "count (pairs)"
        assert raw["colormap_field"] == (False, False) and raw["exclusion"][0] is False

        _select_saxey_mode(view, "significance")  # computing; the raw image stays on display
        assert view._running is not None and view._current_mode() == "significance"
        assert _saxey_presentation(view) == raw
        sig_gates[0].set()
        _wait_until_idle(app, view)
        significance = _saxey_presentation(view)
        assert significance["scale"][0] == "symmetric" and significance["bar_label"] == "significance [sigma]"
        assert significance["colormap_field"] == (True, True)
        assert significance["exclusion"][0] is True and "no partner" in significance["exclusion"][1]
        assert significance["explanation"] != raw["explanation"]
        assert significance["colormap"] != raw["colormap"]

        # Back to raw at another bin width, which is not cached: the significance image stays.
        view._bin_width_spin.setValue(1.5)
        _select_saxey_mode(view, "raw")
        assert view._running is not None and view._current_mode() == "raw"
        assert view._bin_width_spin.value() == 1.5
        assert _saxey_presentation(view) == significance
        raw_gates[1].set()
        _wait_until_idle(app, view)
        assert _saxey_presentation(view)["scale"][0] == "log_counts"
        assert _saxey_presentation(view)["bar_label"] == "count (pairs)"

        # A cache hit: presented as its own result at once.
        view._bin_width_spin.setValue(2.0)
        _select_saxey_mode(view, "significance")
        assert view._running is None
        assert _saxey_presentation(view)["levels"] == significance["levels"]
        assert {**_saxey_presentation(view), "levels": None} == {**significance, "levels": None}
    finally:
        for gate in raw_gates + sig_gates:
            gate.set()
        _close_widget(view)


def _pair_presentation(view):
    """Everything about how the pair correlation plot on display looks: which curves are shown
    and what they hold, the y axis label, the legend, the exclusion line and the explanation."""
    import numpy as np

    curves = (view._curve, view._multiple_curve, view._single_curve)
    return {
        # not the error bars: an `ErrorBarItem` reports itself visible after `setVisible(False)`
        # (as it always did); in the other mode its data are empty
        "visible": tuple(item.isVisible() for item in (*curves, view._guide_line, view._legend)),
        "data": tuple(np.nan_to_num(np.array(item.getData()[1], dtype=float), nan=-1e300).tolist() for item in curves),
        "y_label": view._plot.getAxis("left").labelText,
        # the legend's text is only meaningful (and only compared) while it is shown
        "legend": (view._legend.getLabel(view._multiple_curve).text, view._legend.getLabel(view._single_curve).text)
        if view._legend.isVisible()
        else None,
        "exclusion": (not view._exclusion_label.isHidden(), view._exclusion_label.text()),
        "explanation": view._explanation_label._summary,
    }


def test_pair_correlation_plot_keeps_the_result_on_display_until_the_new_one_is_shown(tmp_path, monkeypatch):
    """Issue #46: while the result of the other mode is computed, the plot still shows the
    previous result -- its curves, y axis label, legend, exclusion line and explanation -- not an
    empty plot of the chosen mode; the mode field and the parameter show the chosen setting.
    The new presentation comes with the new result, and at once for a cache hit."""
    import threading

    from lime_apt.app import detector_view
    from lime_apt.app._stale_hint import COMPUTING_PREVIOUS_TEXT

    app, dataset, view = _pair_cache_setup(tmp_path)
    gate = threading.Event()
    _count_calls(monkeypatch, detector_view, "multiples_vs_successive_singles", gates=[gate])

    def select(mode):
        view._mode_combo.setCurrentIndex(view._mode_combo.findData(mode))

    try:
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        g = _pair_presentation(view)
        assert g["visible"] == (True, False, False, True, False) and g["y_label"] == "g(r)"
        assert any(g["data"][0])  # real curve data

        select("successive_singles")  # computing; the g(r) result stays on display
        assert view._running is not None
        assert view._current_mode() == "successive_singles"
        assert view._parameter_label.text() == "Maximum pulse gap N:"  # the chosen setting
        assert _pair_presentation(view) == g
        assert view._stale_hint.text() == COMPUTING_PREVIOUS_TEXT and view._stale_hint.active

        gate.set()
        _wait_until_idle(app, view)
        singles = _pair_presentation(view)
        assert singles["visible"] == (False, True, True, False, True)
        assert singles["y_label"] == "Probability density"
        assert g["legend"] is None and singles["legend"][0].startswith("Within multiple events")
        assert singles["explanation"] != g["explanation"]
        assert any(singles["data"][1]) and not view._stale_hint.active

        select("event_mixing")  # a cache hit: presented as its own result at once
        assert view._running is None
        assert _pair_presentation(view) == g
        select("successive_singles")
        assert _pair_presentation(view) == singles
    finally:
        gate.set()
        _close_widget(view)


# --- Cancel (issue #46) ---------------------------------------------------------------------


class _HoldAtBlock:
    """Hold the computation at its `at_call`-th block (a call of `module.name`, which the Saxey
    loop makes once per block of pairs) until the test lets it go; counts the blocks done."""

    def __init__(self, monkeypatch, module, name, at_call, block=50):
        import threading

        self.at_call = at_call
        self.calls = 0
        self.armed = False
        self.reached = threading.Event()
        self.go = threading.Event()
        original = getattr(module, name)

        def wrapper(*args, **kwargs):
            if self.armed:
                self.calls += 1
                if self.calls == self.at_call:
                    self.reached.set()
                    assert self.go.wait(30.0), "the test never let this block go"
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)
        monkeypatch.setattr(module, "CONTROL_BLOCK", block)  # small blocks: there is something to stop between

    def wait_reached(self, app, timeout=30.0):
        import time

        deadline = time.monotonic() + timeout
        while not self.reached.is_set() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        assert self.reached.is_set(), "the computation never reached the held block"


def _wait_until(app, condition, timeout=30.0):
    import time

    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert condition()


def _click_cancel(view):
    assert view._stale_hint.active
    view._stale_hint.request_cancel()  # what the status bar's Cancel button does


def test_saxey_cancel_stops_between_blocks_caches_nothing_and_returns_to_the_shown_result(
    tmp_path, monkeypatch
):
    """Issue #46: Cancel in the hint stops the running computation between two blocks. Nothing of
    it is cached, no further block is computed, the hint is gone, and the result on display stays
    with its presentation, the controls set back to its settings."""
    import numpy as np

    from lime_apt.analysis import correlation

    app, dataset, view = _saxey_cache_setup(tmp_path)
    hold = _HoldAtBlock(monkeypatch, correlation, "histogram2d", at_call=3)
    try:
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        raw_presentation = _saxey_presentation(view)
        raw_image = view._image.image.copy()
        raw_key = view._shown[1]
        assert len(dataset.results) == 1

        hold.armed = True
        view._bin_width_spin.blockSignals(True)  # bin width and mode chosen together: one request
        view._bin_width_spin.setValue(1.5)
        view._bin_width_spin.blockSignals(False)
        _select_saxey_mode(view, "significance")
        hold.wait_reached(app)  # the significance is running, held at its third block
        assert view._current_mode() == "significance" and view._running is not None
        _click_cancel(view)
        assert view._stale_hint.text() == "Canceling…"
        assert not view._stale_hint.cancel_enabled
        blocks_when_asked = hold.calls
        hold.go.set()
        _wait_until_idle(app, view)

        assert hold.calls == blocks_when_asked  # the block in hand was finished, none after it
        assert len(dataset.results) == 1 and raw_key in dataset.results  # nothing cached
        assert not view._stale_hint.active
        assert view._current_mode() == "raw" and view._bin_width_spin.value() == 2.0  # back to the shown
        assert view._mass_lo_spin.value() == 0.0 and view._mass_hi_spin.value() == 210.0
        assert _saxey_presentation(view) == raw_presentation
        assert np.array_equal(view._image.image, raw_image, equal_nan=True)
        assert view._running is None and view._queued is None

        # Choosing the cancelled setting again starts it afresh (nothing was kept).
        hold.armed = False
        _select_saxey_mode(view, "significance")
        _wait_until_idle(app, view)
        assert len(dataset.results) == 2
    finally:
        hold.go.set()
        _close_widget(view)


def test_saxey_cancel_starts_the_setting_chosen_meanwhile_at_once(tmp_path, monkeypatch):
    """Issue #46: a setting queued while the cancelled computation ran starts as soon as that one
    has stopped; the cancelled setting is not cached, the queued one is shown and cached."""
    from lime_apt.analysis import correlation

    app, dataset, view = _saxey_cache_setup(tmp_path)
    hold = _HoldAtBlock(monkeypatch, correlation, "histogram2d", at_call=3)
    try:
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        hold.armed = True
        _select_saxey_mode(view, "significance")
        hold.wait_reached(app)
        view._bin_width_spin.setValue(1.5)  # chosen meanwhile: queued behind the running one
        assert view._queued is not None
        _click_cancel(view)
        hold.go.set()
        _wait_until_idle(app, view)

        cancelled_key = ("saxey", "significance", 2.0, (0.0, 210.0), 100, 10, 0)
        queued_key = ("saxey", "significance", 1.5, (0.0, 210.0), 100, 10, 0)
        assert cancelled_key not in dataset.results
        assert queued_key in dataset.results and view._shown[1] == queued_key
        assert view._current_mode() == "significance" and view._bin_width_spin.value() == 1.5
        assert not view._stale_hint.active
        assert _saxey_presentation(view)["scale"][0] == "symmetric"
    finally:
        hold.go.set()
        _close_widget(view)


def test_cancelling_the_first_computation_leaves_an_empty_view_without_a_notice(tmp_path, monkeypatch):
    """Issue #46: with no result on display there is nothing to return to; the notice goes, the
    controls keep the chosen setting, and nothing is cached."""
    from lime_apt.analysis import correlation

    app, dataset, view = _saxey_cache_setup(tmp_path)
    hold = _HoldAtBlock(monkeypatch, correlation, "histogram2d", at_call=3)
    hold.armed = True
    try:
        view.set_dataset(dataset)
        hold.wait_reached(app)
        _click_cancel(view)
        hold.go.set()
        _wait_until_idle(app, view)
        assert not view._stale_hint.active and len(dataset.results) == 0
        assert view._shown is None and view._image.image is None
        assert view._bin_width_spin.value() == 2.0
    finally:
        hold.go.set()
        _close_widget(view)


def test_pair_correlation_cancel_returns_to_the_shown_result_and_its_controls(tmp_path, monkeypatch):
    """Issue #46: the same for the pair correlation view, whose controls are more: mode, the
    parameter of that mode, the multiplicity range and the bin width all go back to the result
    on display; the plot is untouched; nothing of the cancelled setting is cached."""
    import threading

    from lime_apt.app import detector_view

    app, dataset, view = _pair_cache_setup(tmp_path)
    gates = [threading.Event(), threading.Event()]
    gates[0].set()
    calls = _count_calls(monkeypatch, detector_view, "pair_correlation", gates=gates)

    def select(mode):
        view._mode_combo.setCurrentIndex(view._mode_combo.findData(mode))

    try:
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        select("successive_singles")
        _wait_until_idle(app, view)
        view._parameter_spin.setValue(2)
        _wait_until_idle(app, view)
        view._multiplicity.min_spin.setValue(3)
        _wait_until_idle(app, view)
        shown_key = view._shown[1]
        assert shown_key[1:5] == ("successive_singles", 2, detector_view.DEFAULT_BIN_WIDTH_MM, (3, 3))
        presentation = _pair_presentation(view)
        entries = len(dataset.results)

        select("event_mixing")  # window 100, range (3, 3): not computed yet; held at its gate
        _wait_until(app, lambda: len(calls["pair_correlation"]) == 2)
        assert view._running is not None
        assert view._parameter_spin.value() == 100  # the chosen setting
        _click_cancel(view)
        gates[1].set()
        _wait_until_idle(app, view)

        assert len(dataset.results) == entries  # the cancelled one cached nothing
        assert not view._stale_hint.active and view._running is None
        assert view._current_mode() == "successive_singles"
        assert view._parameter_spin.value() == 2 and view._parameter_label.text() == "Maximum pulse gap N:"
        assert view._bin_width_spin.value() == detector_view.DEFAULT_BIN_WIDTH_MM
        assert view._multiplicity.current() == (3, 3)
        assert _pair_presentation(view) == presentation
    finally:
        for gate in gates:
            gate.set()
        _close_widget(view)


def test_closing_a_dataset_stops_its_running_computation_between_blocks(tmp_path, monkeypatch):
    """Issue #46: removing a dataset asks the running computation to stop and waits only for its
    block in hand, not for the rest of the computation whose result nobody can use any more."""
    import threading

    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis import correlation
    from lime_apt.app.main_window import MainWindow

    app, dataset, view = _saxey_cache_setup(tmp_path)
    hold = _HoldAtBlock(monkeypatch, correlation, "histogram2d", at_call=3)
    QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        _populate_stub_dataset(window, "a")
        window._view_area.widget(0).addTab(view, "Saxey")
        hold.armed = True
        _select_saxey_mode(view, "significance")
        _show_event(view)  # in the window's tabs the view is hidden: the change waits for a showing
        hold.wait_reached(app)
        assert view._worker.isRunning()
        worker = view._worker

        threading.Timer(0.3, hold.go.set).start()  # the held block finishes while `_remove_dataset` waits
        window._remove_dataset(0)

        assert not worker.isRunning()
        assert hold.calls == hold.at_call  # no block after the one in hand
        assert worker.cancel_event.is_set()
    finally:
        hold.go.set()
        _close_widget(window)


# --- Color bar label: no scaling suffix (Refs #32) ------------------------------------------


@pytest.mark.parametrize(
    ("scale", "levels"),
    [
        ("log_counts", (0.0, 0.3)),  # log10 of 1 ... 2 counts
        ("log_counts", (0.0, 5.4)),  # the Saxey screenshot: ticks 1, 2, 5
        ("log_counts", (0.0, 9.0)),
        ("symmetric", (-1e-6, 1e-6)),
        ("symmetric", (-0.0005, 0.0005)),
        ("symmetric", (-0.6, 0.6)),
        ("symmetric", (-76.0, 76.0)),
        ("symmetric", (-5000.0, 5000.0)),
        ("symmetric", (-1e7, 1e7)),
    ],
)
def test_color_bar_label_never_carries_a_scaling_suffix(scale, levels):
    """pyqtgraph's axes add "(x0.001)" to a label without units whenever they would show the
    values with an SI prefix. On the color bar the values are not what the ticks say: the log-count
    bar works in log10 with its own tick texts, and the tick labels are never rescaled. The label
    must therefore be the plain text, for small and large ranges alike, on every axis of the bar."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._color_levels_common import ColorLevelsControl, RangeColorBarItem

    QApplication.instance() or QApplication([])
    bar = RangeColorBarItem(colorMap="viridis", label="counts", colorMapMenu=False)
    control = None
    try:
        control = ColorLevelsControl(bar)
        control.set_scale(scale)
        control.set_auto_levels(*levels)
        bar.setLabel("left", "significance [sigma]")  # as the views do after a result
        for side in ("left", "right", "top", "bottom"):
            axis = bar.getAxis(side)
            assert "(x" not in axis.labelString(), (side, axis.labelString())
            assert axis.autoSIPrefixScale == 1.0 and axis.labelUnitPrefix == ""
        assert "significance [sigma]" in bar.getAxis("left").labelString()
    finally:
        if control is not None:
            _close_color_levels_control(control)
        # No `bar.deleteLater()`: it hands the bar to Qt, whose deferred deletion never runs outside
        # an event loop, so the bar and its parentless pyqtgraph menus stayed alive for good
        # (issue #48). Left to Python, the bar goes with the collection after the test.


# --- The hint lives in the main window's status bar (issue #46) ------------------------------


class _StaleBarWindow:
    """A `MainWindow` with one dataset whose Saxey and pair correlation views each show a result
    and then compute another setting that is held at a gate -- the views are stale until the
    test releases the gate (`release`)."""

    def __init__(self, tmp_path, monkeypatch):
        import threading

        from PySide6.QtWidgets import QApplication

        from lime_apt.app import detector_view, saxey_view
        from lime_apt.app.detector_view import PairCorrelationView
        from lime_apt.app.load_worker import Dataset
        from lime_apt.app.main_window import MainWindow
        from lime_apt.app.saxey_view import SaxeyView
        from lime_apt.io.epos import read_epos

        self.app = QApplication.instance() or QApplication([])
        epos_path = tmp_path / "stale_bar.epos"
        make_epos_file(epos_path, [1, 2] * 500 + [4], seed=0)
        self.dataset = Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=None)
        self.gate = threading.Event()
        _count_calls(monkeypatch, saxey_view, "saxey_correlation_significance", gates=[self.gate])
        _count_calls(monkeypatch, detector_view, "multiples_vs_successive_singles", gates=[self.gate])
        self.window = MainWindow()
        self.window._on_dataset_loaded(self.dataset)
        self.tabs = self.window._view_area.currentWidget()
        self.saxey = self._tab(SaxeyView)
        self.pair = self._tab(PairCorrelationView)
        for view in (self.saxey, self.pair):
            _show_event(view)  # each tab has been shown once
            _wait_until_idle(self.app, view)
        self.bar = self.window._stale_bar

    def _tab(self, cls):
        return next(
            self.tabs.widget(i) for i in range(self.tabs.count()) if isinstance(self.tabs.widget(i), cls)
        )

    def make_saxey_stale(self):
        self.tabs.setCurrentWidget(self.saxey)
        _select_saxey_mode(self.saxey, "significance")
        _show_event(self.saxey)  # the setting is changed in the visible tab

    def make_pair_stale(self):
        self.tabs.setCurrentWidget(self.pair)
        self.pair._mode_combo.setCurrentIndex(self.pair._mode_combo.findData("successive_singles"))
        _show_event(self.pair)

    def release(self):
        self.gate.set()
        for view in (self.saxey, self.pair):
            _wait_until_idle(self.app, view)

    def close(self):
        self.gate.set()
        _pump_events(self.app, seconds=0.5)
        _close_widget(self.window)


def _bar_shown(window):
    """(whether the notice is in the status bar, its text)."""
    bar = window._stale_bar
    return (window._stale_bar_shown and not bar.isHidden(), bar.text() if window._stale_bar_shown else "")


def test_status_bar_shows_the_hint_of_the_visible_view_while_its_image_is_old(tmp_path, monkeypatch):
    """The notice is in the status bar while the visible view shows an old result, with the view's
    wording; gone with the result, and never raised for a setting answered from the cache. The
    views no longer hold a notice widget of their own."""
    from lime_apt.app._stale_hint import COMPUTING_PREVIOUS_TEXT, StaleHintBar

    w = _StaleBarWindow(tmp_path, monkeypatch)
    try:
        assert _bar_shown(w.window) == (False, "")
        w.make_saxey_stale()
        assert _bar_shown(w.window) == (True, COMPUTING_PREVIOUS_TEXT)
        w.release()
        assert _bar_shown(w.window) == (False, "")

        _select_saxey_mode(w.saxey, "raw")  # both settings are cached now
        _select_saxey_mode(w.saxey, "significance")
        assert _bar_shown(w.window) == (False, "")
        assert not w.saxey.findChildren(StaleHintBar) and not w.pair.findChildren(StaleHintBar)
    finally:
        w.close()


def test_status_bar_hint_follows_the_visible_tab_and_dataset(tmp_path, monkeypatch):
    """Switching to a tab whose view is not computing (or has no such mechanism) hides the notice,
    switching back shows it again; so does another dataset's tab and back."""
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    w = _StaleBarWindow(tmp_path, monkeypatch)
    try:
        w.make_saxey_stale()
        assert _bar_shown(w.window)[0]
        w.tabs.setCurrentIndex(0)  # mass spectrum: no such mechanism
        assert _bar_shown(w.window) == (False, "")
        w.tabs.setCurrentWidget(w.pair)  # has it, computes nothing
        assert not _bar_shown(w.window)[0]
        w.tabs.setCurrentWidget(w.saxey)
        assert _bar_shown(w.window)[0]

        second = tmp_path / "second.epos"
        make_epos_file(second, [1, 2, 3] * 100, seed=1)
        w.window._on_dataset_loaded(Dataset(name="second", epos=read_epos(second), ranges=None))
        assert not _bar_shown(w.window)[0]  # the new dataset's current tab computes nothing stale
        w.window._dataset_list.setCurrentRow(0)
        assert _bar_shown(w.window)[0]
        w.release()
        _pump_events(w.app, seconds=1.0)
    finally:
        w.close()


def test_status_bar_cancel_acts_on_the_visible_view_only(tmp_path, monkeypatch):
    """Both views compute a stale setting; Cancel in the status bar stops the one in view and
    leaves the other running, and each keeps its own notice state across tab switches."""
    from lime_apt.app._stale_hint import CANCELLING_TEXT

    w = _StaleBarWindow(tmp_path, monkeypatch)
    try:
        w.make_saxey_stale()
        w.make_pair_stale()  # the pair correlation view is the visible one
        assert w.saxey._running is not None and w.pair._running is not None
        w.bar.click_cancel()
        assert w.pair._worker.cancel_event.is_set() and not w.saxey._worker.cancel_event.is_set()
        assert w.bar.text() == CANCELLING_TEXT and not w.bar.cancel_enabled
        assert w.saxey._stale_hint.cancel_enabled and w.saxey._stale_hint.active

        w.tabs.setCurrentWidget(w.saxey)  # the other one's notice, untouched by the click
        assert w.bar.cancel_enabled and w.bar.text() != CANCELLING_TEXT
        w.tabs.setCurrentWidget(w.pair)  # and the cancelled one's still says so
        assert w.bar.text() == CANCELLING_TEXT and not w.bar.cancel_enabled
    finally:
        w.close()


def test_status_bar_hint_is_as_high_as_the_spinner_and_directly_left_of_it(tmp_path, monkeypatch):
    """Same height as the loading animation (fixed: it must not grow the status bar), the same
    vertical center, and to its left, ahead of it, whichever of the two appeared first."""
    w = _StaleBarWindow(tmp_path, monkeypatch)
    try:
        spinner = w.window._spinner
        assert w.bar.minimumHeight() == w.bar.maximumHeight() == spinner.height()
        show_at(w.window, 1100, 700)
        w.make_saxey_stale()
        w.app.processEvents()
        status_bar = w.window.statusBar()
        assert not spinner.isHidden() and not w.bar.isHidden()
        assert w.bar.height() == spinner.height()
        assert w.bar.geometry().right() < spinner.geometry().left()
        assert w.bar.mapTo(status_bar, w.bar.rect().center()).y() == spinner.mapTo(
            status_bar, spinner.rect().center()
        ).y()
    finally:
        w.close()


def test_status_bar_hint_does_not_change_the_plot_size(tmp_path, monkeypatch):
    """The notice used to sit above the plot and shift it by its own height. The plot's size is
    the same with the notice up as without it (the spinner is up in both -- another view is
    computing -- since it is whenever the notice is, and is not what this is about; the plot
    still shows the old result, so its presentation is the same too).

    Both sizes are read once the plot has settled (`_settle_layout`): after the mode switch the
    color bar's tick labels change and the plot squares itself over several passes. With the plot
    391 px high (the Saxey view's divider is 7 px since #26) a single pass read 499 px against 492
    settled -- a reading in the middle of the squaring, not a shift by the notice."""
    w = _StaleBarWindow(tmp_path, monkeypatch)
    try:
        show_at(w.window, 1100, 700)
        w.make_pair_stale()  # another view computes: spinner up, no notice for the Saxey view
        w.tabs.setCurrentWidget(w.saxey)
        w.app.processEvents()
        assert not _bar_shown(w.window)[0] and not w.window._spinner.isHidden()
        w.saxey._mode_combo.blockSignals(True)  # the layout settles once the mode's controls differ
        _select_saxey_mode(w.saxey, "significance")
        w.saxey._mode_combo.blockSignals(False)
        w.app.processEvents()
        _settle_layout(w.saxey._plot, w.saxey._color_bar)
        without_hint = w.saxey._plot.size()
        w.saxey._mode_combo.blockSignals(True)
        _select_saxey_mode(w.saxey, "raw")
        w.saxey._mode_combo.blockSignals(False)
        _select_saxey_mode(w.saxey, "significance")  # the request: the notice appears
        w.app.processEvents()
        assert _bar_shown(w.window)[0]
        _settle_layout(w.saxey._plot, w.saxey._color_bar)
        assert _bar_shown(w.window)[0]
        assert w.saxey._plot.size() == without_hint
    finally:
        w.close()


def test_status_bar_hint_gives_way_in_a_narrow_status_bar(tmp_path, monkeypatch):
    """The notice asks for its full text but may shrink: squeezed, its text is cut short (full text
    as tooltip) and the Cancel button stays whole, so it never pushes the spinner out or widens
    the window. At the window's narrowest it still fits uncut (checked on screenshots)."""
    from lime_apt.app._stale_hint import COMPUTING_PREVIOUS_TEXT

    w = _StaleBarWindow(tmp_path, monkeypatch)
    try:
        show_at(w.window, w.window.width(), w.window.height())
        w.make_saxey_stale()
        w.app.processEvents()
        bar, label, button = w.bar, w.bar._label, w.bar._cancel_button
        assert bar.minimumSizeHint().width() < bar.sizeHint().width() // 2
        assert label.width() >= label.fontMetrics().horizontalAdvance(COMPUTING_PREVIOUS_TEXT)  # uncut
        w.window.statusBar().removeWidget(bar)  # now squeeze it on its own
        bar.setParent(None)
        bar.setFixedWidth(bar.minimumSizeHint().width() + 60)
        bar.show()
        w.app.processEvents()
        assert label.width() < label.fontMetrics().horizontalAdvance(COMPUTING_PREVIOUS_TEXT)
        assert label.toolTip() == COMPUTING_PREVIOUS_TEXT
        assert button.geometry().right() <= bar.width() and button.geometry().left() > label.geometry().left()
        bar.hide()
    finally:
        w.close()
        _close_widget(bar)  # taken out of the window above, so it did not go with it


def test_status_bar_hint_is_only_as_wide_as_its_content_and_leaves_the_message_its_room(
    tmp_path, monkeypatch
):
    """Follow-up: the notice is text + button + margins wide, not more (the button directly behind
    the text), at the normal window width and at the narrowest; the status message on the left
    stays in view with the room for its whole text."""
    w = _StaleBarWindow(tmp_path, monkeypatch)
    try:
        status_bar = w.window.statusBar()
        show_at(w.window, w.window.width(), w.window.height())
        w.make_saxey_stale()
        status_bar.showMessage("Loaded stale_bar.epos")  # stays, unlike the 5 s one of a load
        for width in (1280, 100):  # 100: as narrow as the window lets itself be
            w.window.resize(width, 700)
            w.app.processEvents()
            bar, label, button = w.bar, w.bar._label, w.bar._cancel_button
            margins = bar.layout().contentsMargins()
            content = (
                label.sizeHint().width() + button.sizeHint().width() + bar.layout().spacing()
                + margins.left() + margins.right()
            )
            assert bar.width() <= content, (width, bar.width(), content)
            assert button.geometry().left() - label.geometry().right() <= bar.layout().spacing() + 1
            message = status_bar.currentMessage()
            assert message
            room = bar.geometry().left() - status_bar.contentsRect().left()
            assert room >= status_bar.fontMetrics().horizontalAdvance(message), (width, room)
    finally:
        w.close()


def test_status_bar_and_plot_keep_their_size_with_and_without_spinner_and_hint(tmp_path, monkeypatch):
    """Follow-up: the status bar reserves the spinner's height for good, so neither the spinner nor
    the notice appearing changes the bar's height or the plots' geometry."""
    w = _StaleBarWindow(tmp_path, monkeypatch)
    try:
        show_at(w.window, 1100, 700)
        w.tabs.setCurrentWidget(w.saxey)
        _pump_events(w.app, seconds=0.5)
        status_bar = w.window.statusBar()

        def measure():
            w.app.processEvents()
            return status_bar.height(), w.saxey._plot.geometry(), w.saxey._plot.mapTo(w.window, w.saxey._plot.pos())

        idle = measure()
        assert w.window._spinner.isHidden() and not _bar_shown(w.window)[0]
        w.make_pair_stale()  # another view computes: spinner, no notice
        w.tabs.setCurrentWidget(w.saxey)
        assert not w.window._spinner.isHidden() and not _bar_shown(w.window)[0]
        assert measure() == idle
        w.saxey._mode_combo.blockSignals(True)
        _select_saxey_mode(w.saxey, "significance")
        w.saxey._mode_combo.blockSignals(False)
        idle = measure()  # (the mode's own controls settle once)
        w.saxey._mode_combo.blockSignals(True)
        _select_saxey_mode(w.saxey, "raw")
        w.saxey._mode_combo.blockSignals(False)
        _select_saxey_mode(w.saxey, "significance")  # spinner and notice
        assert _bar_shown(w.window)[0]
        assert measure() == idle
        w.release()  # nothing computes: neither (the plot now shows the new result, so only the bar)
        assert w.window._spinner.isHidden() and not _bar_shown(w.window)[0]
        assert measure()[0] == idle[0]
    finally:
        w.close()


def test_status_bar_draws_no_separator_lines_between_hint_spinner_and_reserve(tmp_path, monkeypatch):
    """Follow-up: the Windows styles draw a line to the right of every status bar item, so there
    were three of them in the notice state (after the notice, after the invisible height reserve,
    after the spinner). In an image of the status bar, no device pixel column outside the spinner
    and right of the notice is a line, i.e. differs from the bar's background in its whole
    height; in both themes. (The size grip's dots at the bottom edge are not a line.)"""
    from lime_apt.app._plot_common import DARK, LIGHT, set_theme

    w = _StaleBarWindow(tmp_path, monkeypatch)
    try:
        show_at(w.window, 1280, 700)
        w.make_saxey_stale()
        w.app.processEvents()
        status_bar, spinner = w.window.statusBar(), w.window._spinner
        assert _bar_shown(w.window)[0] and not spinner.isHidden()
        background = status_bar.palette().window().color().name()
        for theme in (DARK, LIGHT):
            set_theme(theme)
            w.app.processEvents()
            image = status_bar.grab().toImage()
            scale = image.devicePixelRatio()
            assert image.pixelColor(int(2 * scale), 1).name() == background  # the reference is the bar's
            left = int((w.bar.mapTo(status_bar, w.bar.rect().topRight()).x() + 1) * scale)
            spinner_left = int(spinner.mapTo(status_bar, spinner.rect().topLeft()).x() * scale)
            spinner_right = int((spinner.mapTo(status_bar, spinner.rect().topLeft()).x() + spinner.width()) * scale)
            top, bottom = int(4 * scale), int((status_bar.height() - 6) * scale)  # clear of the grip
            lines = [
                x
                for x in [*range(left, spinner_left), *range(spinner_right, image.width())]
                if all(image.pixelColor(x, row).name() != background for row in range(top, bottom))
            ]
            assert not lines, (theme, lines)
    finally:
        set_theme(DARK)
        w.close()


def _multiplicity_stats_from_event_counts(event_counts):
    """`MultiplicityStatistics` of a dataset with `event_counts[m - 1]` events of multiplicity m."""
    import numpy as np

    from lime_apt.analysis.multiplicity import multiplicity_statistics

    sizes = np.repeat(np.arange(1, len(event_counts) + 1), event_counts)
    return multiplicity_statistics(np.repeat(sizes, sizes), np.repeat(np.arange(sizes.size), sizes))


def test_multiplicity_view_marks_unreliable_and_negative_corrected_counts():
    """Issue #28: with the efficiency correction on, the table gets a column with the corrected
    event counts and their statistical errors. Counts above "Reliable up to m" (default 4) are
    gray, in parentheses and say why in their tooltip; a negative count is highlighted, marked on
    the chart's axis and named in a notice. Nothing of this without the correction.

    The distribution has a step at its upper end (as many events of m = 7 as of m = 6), which the
    correction with epsilon = 0.8 turns into -257 +- 73 events at m = 6."""
    import numpy as np
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.multiplicity import correct_multiplicity_for_efficiency
    from lime_apt.app.multiplicity_view import MultiplicityView

    QApplication.instance() or QApplication([])
    stats = _multiplicity_stats_from_event_counts([5000, 2000, 900, 400, 180, 90, 90])
    expected = correct_multiplicity_for_efficiency(stats, 0.80, 0.02)
    assert [int(m) for m in expected.multiplicities[expected.event_counts < 0]] == [6]

    view = _showing(MultiplicityView())
    try:
        view._on_result(stats)
        header = lambda col: view._table.horizontalHeaderItem(col)
        assert view._table.columnCount() == 5
        assert view._negative_notice.isHidden()
        assert not view._reliable_spin.isEnabled()
        assert view._reliable_spin.value() == 4
        assert "Some LEAP 5000 XS datasets have such a step at m = 8" in view._reliable_spin.toolTip()

        view._correction_checkbox.setChecked(True)
        assert view._reliable_spin.isEnabled()
        assert view._table.columnCount() == 6 and view._table.rowCount() == 7
        assert header(5).text() == "Events (corr.)"
        assert "counting noise" in header(5).toolTip() and "not the distortion" in header(5).toolTip()
        gray = view.palette().color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text)
        for row in range(7):
            item = view._table.item(row, 5)
            m = row + 1
            from lime_apt.core.number_format import format_number
            text = f"{format_number(expected.event_counts[row], 0, grouped=False)} ± {format_number(expected.event_counts_err[row], 0, grouped=False)}"
            if m <= 4:
                assert item.text() == text
                assert "Not reliable" not in item.toolTip()
            else:
                assert item.text() == f"({text})"
                assert "Not reliable: above" in item.toolTip() and "= 4" in item.toolTip()
                if m != 6:
                    assert item.foreground().color() == gray
            assert ("Negative:" in item.toolTip()) == (m == 6)
        negative = view._table.item(5, 5)
        assert negative.text() == "(-257 ± 73)"
        assert "3.5 statistical errors below zero" in negative.toolTip()
        assert "does not fit the model" in negative.toolTip()
        assert negative.background().color() != view._table.item(4, 5).background().color()
        assert not view._negative_notice.isHidden()
        assert view._negative_notice.text().startswith("Negative corrected event count at m = 6: more than 3 ")
        assert "does not fit the model" in view._negative_notice.text()
        # On the chart: a marker on the axis where the negative bar would be.
        x, y = view._negative_markers.getData()
        assert list(x) == [6.175] and list(y) == [0.0]
        assert view._negative_markers in view._plot.getPlotItem().items

        # The explanation says what the error is and is not, why the limit, and that the PME holds.
        view._explanation_label._apply_state(True)
        details = view._explanation_label._body_label.text()
        for part in (
            "It shows the noise, not the distortion by a step",
            "Some LEAP 5000 XS datasets have a step at m = 8",
            "The corrected PME is robust against this",
            "well under one percentage point",
        ):
            assert part in details, part
        assert "well under one percentage point" in view._corrected_pme_tile.toolTip()

        # The limit is a display setting: it moves the marking, not the numbers.
        tile = view._corrected_pme_tile.value_label.text()
        view._reliable_spin.setValue(5)
        assert view._table.item(4, 5).text() == f"{expected.event_counts[4]:.0f} ± {expected.event_counts_err[4]:.0f}"
        assert view._table.item(5, 5).text() == "(-257 ± 73)"
        assert view._corrected_pme_tile.value_label.text() == tile
        view._reliable_spin.setValue(7)  # nothing marked as not reliable; the negative count still is
        assert view._table.item(5, 5).text() == "-257 ± 73"
        assert "Negative:" in view._table.item(5, 5).toolTip()
        assert not view._negative_notice.isHidden()

        # n_max above the observed range: rows for it, nothing observed there.
        view._n_max_spin.setValue(9)
        assert view._table.rowCount() == 9
        assert [view._table.item(8, col).text() for col in range(5)] == ["9", "–", "–", "–", "–"]
        assert view._table.item(8, 5).text() == "(0 ± 0)"  # above the limit of 7
        view._n_max_spin.setValue(7)

        # A distribution without a step: no negative count, no notice, no marker.
        smooth = _multiplicity_stats_from_event_counts([5000, 2000, 800, 320, 128, 51, 20])
        assert np.all(correct_multiplicity_for_efficiency(smooth, 0.80, 0.02).event_counts > 0)
        view._on_result(smooth)
        assert view._negative_notice.isHidden()
        assert view._negative_markers is None
        assert view._table.columnCount() == 6

        # Correction off: the column, the notice and the marker are gone.
        view._on_result(stats)
        assert not view._negative_notice.isHidden()
        view._correction_checkbox.setChecked(False)
        assert view._table.columnCount() == 5 and view._table.rowCount() == 7
        assert view._negative_notice.isHidden()
        assert view._negative_markers is None
    finally:
        _close_widget(view)


def test_multiplicity_view_notice_only_for_negative_counts_that_matter():
    """Issue #28: the notice above the chart appears only for a negative corrected count more
    than 3 statistical errors below zero, or one at a multiplicity marked as reliable. A negative
    count within 3 errors above the limit stays marked in the table and the chart, without notice.

    [5000, 2000, 900, 400, 180, 90, 70] events of m = 1..7, epsilon = 0.8: m = 6 corrected to
    -124 +- 65, 1.9 errors below zero."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.multiplicity import correct_multiplicity_for_efficiency
    from lime_apt.app import multiplicity_view
    from lime_apt.app.multiplicity_view import MultiplicityView

    QApplication.instance() or QApplication([])
    assert multiplicity_view._NEGATIVE_NOTICE_SIGMAS == 3.0
    stats = _multiplicity_stats_from_event_counts([5000, 2000, 900, 400, 180, 90, 70])
    expected = correct_multiplicity_for_efficiency(stats, 0.80, 0.02)
    sigmas = -expected.event_counts / expected.event_counts_err
    assert [round(float(value), 1) for value in sigmas if value > 0] == [1.9]

    view = _showing(MultiplicityView())
    try:
        view._on_result(stats)
        view._correction_checkbox.setChecked(True)
        # Within 3 errors, above the limit of 4: marked, but no notice.
        assert view._negative_notice.isHidden()
        assert "Negative: 1.9 statistical errors below zero" in view._table.item(5, 5).toolTip()
        x, _ = view._negative_markers.getData()
        assert list(x) == [6.175]
        # The same count at a multiplicity marked as reliable: notice.
        view._reliable_spin.setValue(6)
        assert not view._negative_notice.isHidden()
        assert "at m = 6:" in view._negative_notice.text()
        view._reliable_spin.setValue(5)
        assert view._negative_notice.isHidden()
        # With the threshold below 1.9 errors the same count raises the notice.
        multiplicity_view._NEGATIVE_NOTICE_SIGMAS = 1.5
        try:
            view._update_correction()
            assert not view._negative_notice.isHidden()
        finally:
            multiplicity_view._NEGATIVE_NOTICE_SIGMAS = 3.0
    finally:
        _close_widget(view)


def test_multiplicity_view_y_axis_is_framed_for_observed_and_reliable_bars():
    """Issue #28: the y range follows the observed bars and the corrected bars up to "Reliable up
    to m". A not reliable corrected bar taller than that is cut off at the top of the frame and
    marked there by a triangle whose tooltip carries the value.

    Events of m = 1..9 shaped like a measured dataset with a step at m = 8. With the limit at 1 the frame is
    set by the observed bar of m = 2 (34 000 ions plus error and headroom: 35 974); the corrected
    bar of m = 2 (41 568) reaches beyond it and is cut, the one of m = 8 (34 451) fits and is
    not. With the limit at 4 the corrected bar of m = 2 sets the frame and nothing is cut."""
    import numpy as np
    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.multiplicity import correct_multiplicity_for_efficiency
    from lime_apt.app import multiplicity_view
    from lime_apt.app.multiplicity_view import MultiplicityView

    QApplication.instance() or QApplication([])
    stats = _multiplicity_stats_from_event_counts([20000, 17000, 6200, 3200, 2000, 1360, 1110, 1150, 190])
    expected = correct_multiplicity_for_efficiency(stats, 0.80, 0.02)
    m = np.arange(1, 10)
    corrected_ions = m * expected.event_counts
    corrected_errors = m * expected.event_counts_err
    observed_top = float(np.max(stats.ion_counts + stats.ion_counts_err))

    def bar_tops(view):
        tops = []
        for item in view._plot.getPlotItem().items:
            if isinstance(item, pg.BarGraphItem):
                tops.extend(np.atleast_1d(item.opts["height"]).tolist())
        return tops

    view = _showing(MultiplicityView())
    try:
        view._on_result(stats)
        view._correction_checkbox.setChecked(True)

        # Limit 4: the corrected bar of m = 2 is reliable and sets the frame; nothing is cut.
        frame = float(corrected_ions[1] + corrected_errors[1]) * multiplicity_view._Y_HEADROOM
        # The frame of the bars; the range may be taller where the legend needs the room (issue #86).
        assert view._framed[1] == pytest.approx(frame)
        assert view._plot.getViewBox().viewRange()[1][1] >= frame * (1 - 1e-9)
        assert view._cut_markers is None
        assert max(bar_tops(view)) == pytest.approx(corrected_ions[1])

        # Limit 1: only m = 1 is reliable; the frame follows the observed bar of m = 2.
        view._reliable_spin.setValue(1)
        frame = observed_top * multiplicity_view._Y_HEADROOM
        assert corrected_ions[1] > frame > corrected_ions[7]
        # The frame of the bars; the range may be taller where the legend needs the room (issue #86).
        assert view._framed[1] == pytest.approx(frame)
        assert view._plot.getViewBox().viewRange()[1][1] >= frame * (1 - 1e-9)
        assert max(bar_tops(view)) == pytest.approx(frame)  # no bar reaches beyond the frame
        x, y = view._cut_markers.getData()
        assert list(x) == [2.175]
        assert np.all((y > observed_top) & (y < frame))  # inside the headroom, fully visible
        from lime_apt.core.number_format import format_number

        tips = [point.data() for point in view._cut_markers.points()]
        assert tips[0] == (
            f"m = 2: {format_number(corrected_ions[1], 0, grouped=True)} ± {format_number(corrected_errors[1], 0, grouped=True)} ions in corrected events "
            "(not reliable; the bar is cut off at the top of the chart)"
        )
        assert len(tips) == 1
        assert corrected_ions[7] == pytest.approx(sorted(bar_tops(view))[-2])  # m = 8 drawn in full
        assert view._cut_markers.opts["hoverable"]
        assert view._cut_markers.opts["tip"](x=2.175, y=1.0, data=tips[0]) == tips[0]
        # The negative count at m = 7 (9.3 errors below zero) keeps its marker and its notice.
        assert list(view._negative_markers.getData()[0]) == [7.175]
        assert view._negative_markers.points()[0].data().endswith("(negative, no bar)")
        assert not view._negative_notice.isHidden()

        # Correction off: the frame is the observed bars', no markers.
        view._correction_checkbox.setChecked(False)
        assert view._cut_markers is None and view._negative_markers is None
        assert view._plot.getViewBox().viewRange()[1] == pytest.approx([0.0, frame])
    finally:
        _close_widget(view)


def _dataset_with_split_bursts(seed=11, n_events=20_000):
    """A dataset in memory in which 40 % of the events of 8 hits are continued in the next pulse
    (`test_split_events._random_events`), for the section "Events split across pulses"."""
    from types import SimpleNamespace

    import numpy as np
    from test_split_events import _random_events

    from lime_apt.app.load_worker import Dataset

    (tof, event, pslep), sizes, _, _ = _random_events(np.random.default_rng(seed), n_events, split_share=0.4)
    epos = SimpleNamespace(tof=tof, event=event, pslep=pslep, mult=np.repeat(sizes, sizes), m_n=tof)
    return Dataset(name=f"split-{seed}", epos=epos, ranges=None)


def _wait_for_split_result(app, view, timeout=30.0):
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        worker = view._split_worker
        if view._split_panel.result() is not None and (worker is None or not worker.isRunning()):
            app.processEvents()
            return
        time.sleep(0.01)
    raise AssertionError("the diagnosis of split events did not finish")


def test_multiplicity_view_split_events_section_computes_when_opened_and_changes_nothing_else():
    """Issue #28: the section "Events split across pulses" is collapsed by default and computes
    nothing until it is opened; then it shows the table per multiplicity of the event before, the
    histogram with the shuffled control and the late-ion curve. Its explanation says that it
    shows the splitting and corrects nothing, and the multiplicity table above stays as it was."""
    import re

    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.split_events import split_event_diagnosis
    from lime_apt.app.multiplicity_view import MultiplicityView

    app = QApplication.instance() or QApplication([])
    dataset = _dataset_with_split_bursts()
    epos = dataset.epos
    expected = split_event_diagnosis(epos.tof, epos.event, epos.pslep)

    view = _showing(MultiplicityView())
    try:
        panel = view._split_panel
        assert panel._header.text() == "Events split across pulses"
        assert not panel.is_expanded() and panel._content.isHidden()
        view.set_dataset(dataset)
        _wait_for_worker(app, view)
        assert view._split_worker is None and panel.result() is None  # collapsed: nothing computed
        table_before = [view._table.item(row, col).text() for row in range(view._table.rowCount()) for col in range(5)]
        pme_before = view._pme_tile.value_label.text()

        panel.set_expanded(True)
        assert not panel._content.isHidden()
        assert view._split_worker is not None
        _wait_for_split_result(app, view)
        table = panel._table
        assert table.rowCount() == 6 and table.columnCount() == 8
        assert [table.item(row, 0).text() for row in range(6)] == ["1", "2–4", "5–7", "8", "9", "≥ 10"]
        row = 3  # the events of 8 hits
        assert table.item(row, 1).text() == str(int(expected.n_predecessors[row]))
        assert table.item(row, 3).text() == str(int(expected.n_pairs[row]))
        within = f"{100 * expected.within[row]:.1f} ± {100 * expected.within_err[row]:.1f}"
        assert table.item(row, 5).text() == (
            f"{within} / {100 * expected.within_shuffled[row]:.1f} / {100 * expected.within_later[row]:.1f}"
        )
        assert table.item(row, 6).text() == f"{100 * expected.before[row]:.1f} / {100 * expected.before_shuffled[row]:.1f}"
        assert table.item(row, 7).text() == f"{100 * expected.excess[row]:.1f} ± {100 * expected.excess_err[row]:.1f}"
        assert expected.excess[row] > 0.3  # the planted split bursts
        assert table.item(4, 3).text() == "0" and table.item(4, 7).text() == "–"  # no events of 9 hits
        for col in range(8):
            assert table.horizontalHeaderItem(col).toolTip()
        # The histogram shows the class of 8 hits by default: measured and shuffled control.
        assert panel._class_combo.currentText() == "8"
        names = [item.name() for item in panel._histogram_plot.getPlotItem().listDataItems()]
        assert names == ["measured", "shuffled control"]
        measured = panel._histogram_plot.getPlotItem().listDataItems()[0]
        x, y = measured.getData()
        assert x.size == y.size + 1 and x[0] == -500 and x[-1] == 500
        assert y.sum() * expected.n_pairs[row] / 100 == pytest.approx(expected.histogram[row].sum())
        assert len(panel._late_plot.getPlotItem().listDataItems()) == 1
        assert "Window 50 ns" in panel._status_label.text()
        # The explanation: what it is, that it corrects nothing, and where it is computed.
        card = panel._explanation_label
        card._apply_state(True)
        text = re.sub(r"<[^>]+>", "", card._body_label.text())
        for part in (
            "the pulse gap of 1 between them is then not a pulse",
            "it corrects nothing",
            "A split burst shows as more pairs after the end",
            "Computed in: lime_apt.analysis.split_events.split_event_diagnosis; reference: ",
            "lime_apt.reference.split_events",
            "User guide: Events split across pulses",
        ):
            assert part in text, part
        # Nothing above it changed.
        assert [view._table.item(r, c).text() for r in range(view._table.rowCount()) for c in range(5)] == table_before
        assert view._pme_tile.value_label.text() == pme_before

        # Another class in the histogram: no new computation.
        worker = view._split_worker
        panel._class_combo.setCurrentText("1")
        assert view._split_worker is worker
        y_single = panel._histogram_plot.getPlotItem().listDataItems()[0].getData()[1]
        assert y_single.sum() * expected.n_pairs[0] / 100 == pytest.approx(expected.histogram[0].sum())

        # Another window: computed again, the class shown is kept.
        panel._window_spin.setValue(100)
        assert view._split_worker is not worker
        _wait_for_split_result(app, view)
        _wait_until(app, lambda: "Window 100 ns" in panel._status_label.text())
        wider = split_event_diagnosis(epos.tof, epos.event, epos.pslep, window_ns=100.0)
        assert table.item(3, 7).text() == f"{100 * wider.excess[3]:.1f} ± {100 * wider.excess_err[3]:.1f}"
        assert panel._class_combo.currentText() == "1"

        # Collapsed: another dataset clears the section and computes nothing; opened again, it does.
        panel.set_expanded(False)
        worker = view._split_worker
        other = _dataset_with_split_bursts(seed=12)
        view.set_dataset(other)
        _wait_for_worker(app, view)
        assert view._split_worker is worker and panel.result() is None and table.rowCount() == 0
        panel.set_expanded(True)
        _wait_for_split_result(app, view)
        again = split_event_diagnosis(other.epos.tof, other.epos.event, other.epos.pslep, window_ns=100.0)
        assert table.item(3, 3).text() == str(int(again.n_pairs[3]))
    finally:
        _close_widget(view)


def test_multiplicity_view_scrolls_when_the_split_events_section_is_expanded():
    """Issue #28: with the section "Events split across pulses" expanded, the chart with the table
    and the section each keep a minimum height, and the content of the view below the control rows
    scrolls vertically where the window is too small for both; the view jumps to the section when
    it is opened. Collapsed, chart and table fill the height as before and there is no scroll
    bar. There is never a horizontal scroll bar, and the view does not ask for more room."""
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.multiplicity_view import (
        CHART_MIN_HEIGHT_EXPANDED,
        MultiplicityView,
    )
    from lime_apt.app.split_events_panel import EXPANDED_MIN_HEIGHT

    app = QApplication.instance() or QApplication([])
    assert CHART_MIN_HEIGHT_EXPANDED >= 300 and EXPANDED_MIN_HEIGHT >= 400

    view = _showing(MultiplicityView())
    try:
        view.resize(1000, 520)
        view.set_dataset(_dataset_with_split_bursts())
        _wait_for_worker(app, view)
        _pump_events(app, 0.2)
        panel = view._split_panel
        minimum_collapsed = view.minimumSizeHint()

        panel.set_expanded(True)
        _wait_for_split_result(app, view)
        _pump_events(app, 0.3)
        assert view.height() == 520
        assert view._plot.height() >= CHART_MIN_HEIGHT_EXPANDED
        assert view._table.height() >= CHART_MIN_HEIGHT_EXPANDED - 10
        assert panel.height() >= EXPANDED_MIN_HEIGHT
        scroll = view._content_scroll
        bar = scroll.verticalScrollBar()
        assert bar.isVisible() and bar.maximum() > 0
        assert not scroll.horizontalScrollBar().isVisible()
        assert scroll.widget().width() == scroll.viewport().width()
        # It jumped to the section: its header is in the viewport.
        assert bar.value() > 0
        header_top = panel.mapTo(scroll.viewport(), QPoint(0, 0)).y()
        assert 0 <= header_top < scroll.viewport().height() - panel._header.height()
        # The window's minimum did not grow with the section.
        assert view.minimumSizeHint().height() == minimum_collapsed.height()

        # Collapsed again in the small window: as before, no scroll bar, the chart fills the height.
        panel.set_expanded(False)
        _pump_events(app, 0.3)
        assert bar.maximum() == 0 and not bar.isVisible()
        assert scroll.widget().height() == scroll.viewport().height()
        assert view._plot.height() < CHART_MIN_HEIGHT_EXPANDED
        assert view._plot.height() + panel.height() >= scroll.viewport().height() - 20
        assert view.minimumSizeHint() == minimum_collapsed
    finally:
        _close_widget(view)


def test_views_that_read_a_pulse_gap_of_one_as_the_next_pulse_point_to_the_split_events_section():
    """Issue #28: after a large event a pulse gap of 1 is partly a burst written as two events.
    The explanations of the succession, pulse statistics and pair correlation views say so and
    name the section of the multiplicity view that measures it."""
    import re
    from pathlib import Path

    import lime_apt.app

    folder = Path(lime_apt.app.__file__).parent
    for name in ("succession_view.py", "pulse_statistics_view.py", "detector_view.py"):
        source = (folder / name).read_text(encoding="utf-8")
        joined = re.sub(r'"\s*\n\s*"', "", source)  # string literals continued on the next line
        assert 'Multiplicity statistics, \\"Events split across pulses\\"' in joined, name
