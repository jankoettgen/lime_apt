"""The user guide from the program (issue #118): Help -> User guide, F1 and the link of a tab's
explanation card open the right page at the right anchor.

`QDesktopServices.openUrl` is not called: `_user_guide._open_url` is replaced by a recorder, and the
forwarding pages go into the test's folder. What a test checks is the URL the browser would get
and, for an anchor, that the page it opens forwards to `index.html#<anchor>` of the guide.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QUrl
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QApplication

from lime_apt.app import _user_guide
from lime_apt.app._code_references import (
    CODE_REFERENCES,
    SPLIT_EVENTS_REFERENCE,
)

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "user_guide" / "index.html"


@pytest.fixture
def opened(monkeypatch, tmp_path):
    """The URLs the program asked the browser to open, in order."""
    urls: list[QUrl] = []

    def record(url: QUrl) -> bool:
        urls.append(QUrl(url))
        return True

    monkeypatch.setattr(_user_guide, "_open_url", record)
    monkeypatch.setattr(_user_guide, "forward_folder", lambda: tmp_path / "forward")
    QApplication.instance() or QApplication([])
    return urls


def _target(url: QUrl) -> tuple[Path, str]:
    """The page a URL finally shows and its anchor: a forwarding page is followed."""
    path = Path(url.toLocalFile())
    if path.name == "index.html":
        return path, url.fragment()
    text = path.read_text(encoding="utf-8")
    refresh = re.search(r'http-equiv="refresh" content="0; url=([^"]+)"', text).group(1)
    replaced = re.search(r"location\.replace\(\"([^\"]+)\"\)", text).group(1)
    assert refresh.replace("&amp;", "&") == replaced, "the meta refresh and the script go to different places"
    target = QUrl(replaced)
    return Path(target.toLocalFile()), target.fragment()


def test_the_page_is_found_in_the_checkout():
    assert _user_guide.guide_page() == GUIDE.resolve() or _user_guide.guide_page() == GUIDE


def test_guide_url_without_an_anchor_is_the_page_itself(opened):
    url = _user_guide.guide_url(None)
    assert Path(url.toLocalFile()).resolve() == GUIDE.resolve()
    assert not url.hasFragment()


def test_an_anchor_opens_a_page_that_forwards_to_it(opened):
    url = _user_guide.guide_url("multiplicity-split-events")
    page, anchor = _target(url)
    assert page.resolve() == GUIDE.resolve() and anchor == "multiplicity-split-events"
    assert Path(url.toLocalFile()).parent == _user_guide.forward_folder()


def test_a_path_with_spaces_and_umlauts_survives_the_forwarding_page(opened, monkeypatch, tmp_path):
    """The installed program lives under "C:\\Program Files\\LIME"; the forwarding page must give the
    browser a valid, encoded URL of such a path."""
    folder = tmp_path / "Program Files" / "LIME Köttgen"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<!DOCTYPE html>", encoding="utf-8")
    monkeypatch.setattr(_user_guide, "PACKAGE_FOLDER", folder)
    page, anchor = _target(_user_guide.guide_url("field"))
    assert page == folder / "index.html" and anchor == "field"


def test_without_a_guide_nothing_is_opened_and_it_says_so(opened, monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(_user_guide, "PACKAGE_FOLDER", tmp_path / "none")
    monkeypatch.setattr(_user_guide, "CHECKOUT_FOLDER", tmp_path / "none either")
    assert _user_guide.open_guide("field") is False
    assert opened == []
    assert "user guide was not found" in caplog.text


@pytest.mark.parametrize("title", sorted(CODE_REFERENCES))
def test_the_explanation_card_of_a_tab_links_to_its_chapter(title, opened):
    from test_app import _close_widget
    from test_code_map import _view_class_of

    reference = CODE_REFERENCES[title]
    view = _view_class_of(title)()
    try:
        card = view._explanation_label
        assert card.guide_anchor() == reference.guide
        card._apply_state(True)
        text = card._body_label.text()
        assert f'href="guide:{reference.guide}"' in text
        assert re.sub(r"<[^>]+>", "", text).rstrip().endswith(reference.guide_text())
        card._body_label.linkActivated.emit(f"guide:{reference.guide}")
        assert len(opened) == 1
        page, anchor = _target(opened[0])
        assert page.resolve() == GUIDE.resolve() and anchor == reference.guide
    finally:
        _close_widget(view)


def test_the_split_events_card_links_to_its_section(opened):
    from test_app import _close_widget

    from lime_apt.app.split_events_panel import SplitEventsPanel

    panel = SplitEventsPanel()
    try:
        card = panel._explanation_label
        assert card.guide_anchor() == SPLIT_EVENTS_REFERENCE.guide
        assert card.code_reference() == SPLIT_EVENTS_REFERENCE.line()
        card._apply_state(True)
        assert f'href="guide:{SPLIT_EVENTS_REFERENCE.guide}"' in card._body_label.text()
    finally:
        _close_widget(panel)


def test_the_link_of_the_card_is_in_the_brand_green():
    from test_app import _close_widget

    from lime_apt.app._brand import brand_green
    from lime_apt.app._explanation_common import CollapsibleExplanation

    QApplication.instance() or QApplication([])
    card = CollapsibleExplanation("summary", "details")
    try:
        card.set_code_reference("Field")
        card._apply_state(True)
        light = card.palette().window().color().lightness() > 127
        r, g, b = brand_green(light)
        assert f"color:#{r:02x}{g:02x}{b:02x}" in card._body_label.text()
    finally:
        _close_widget(card)


def _window():
    from lime_apt.app.main_window import MainWindow

    return MainWindow()


def test_help_user_guide_opens_the_beginning_and_comes_first_in_the_help_menu(opened):
    from test_app import _close_widget

    window = _window()
    try:
        menu = next(a.menu() for a in window.menuBar().actions() if a.menu() and window._guide_action in a.menu().actions())
        actions = menu.actions()
        assert window._open_log_action in actions and window._about_action in actions  # the Help menu
        assert actions[0] is window._guide_action
        assert window._guide_action.text() == "&User guide"
        window._guide_action.trigger()
        page, anchor = _target(opened[-1])
        assert page.resolve() == GUIDE.resolve() and anchor == ""
    finally:
        _close_widget(window)


def test_f1_opens_the_chapter_of_the_current_tab(opened, tmp_path):
    from synthetic import make_epos_file
    from test_app import _close_widget, _pump_events

    from lime_apt.app._view_tabs import VIEW_TABS
    from lime_apt.app.main_window import Dataset
    from lime_apt.io.epos import read_epos

    app = QApplication.instance()
    window = _window()
    try:
        assert window._chapter_action.shortcut() == QKeySequence(QKeySequence.StandardKey.HelpContents)
        window._chapter_action.trigger()  # no dataset: the beginning
        assert _target(opened[-1])[1] == ""

        epos_path = tmp_path / "small.epos"
        make_epos_file(epos_path, [1, 2, 1, 3, 1, 1, 2], seed=0)
        window._on_dataset_loaded(Dataset(name=epos_path.name, epos=read_epos(epos_path), ranges=None))
        _pump_events(app, seconds=0.3)
        tabs = window._view_area.currentWidget()
        for index in (2, 10, 0):
            tabs.setCurrentIndex(index)
            window._chapter_action.trigger()
            expected = CODE_REFERENCES[VIEW_TABS[index].name].guide
            assert _target(opened[-1])[1] == expected, VIEW_TABS[index].name

        window._show_meta_analysis()
        window._chapter_action.trigger()
        assert _target(opened[-1])[1] == "meta-analysis"
    finally:
        _close_widget(window)
