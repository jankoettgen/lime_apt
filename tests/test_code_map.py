"""`docs/code_map.md` and the "Computed in" line of every tab stay true (issue #36).

The map says, per tab, which functions compute what the tab shows, which reference
implementation to read and which chapter of `docs/user_guide.md` explains it (issue #118). It is only worth
something while every tab is in it and every name in it exists; a renamed function or a new tab
must fail here.
"""

import importlib
import re
from pathlib import Path

import pytest

from lime_apt.app._code_references import CODE_REFERENCES
from lime_apt.app._view_tabs import VIEW_TABS

ROOT = Path(__file__).resolve().parents[1]
CODE_MAP = (ROOT / "docs" / "code_map.md").read_text(encoding="utf-8")
GUIDE = (ROOT / "docs" / "user_guide.md").read_text(encoding="utf-8")
MAIN_WINDOW = (ROOT / "src" / "lime_apt" / "app" / "main_window.py").read_text(encoding="utf-8")

DOTTED_NAME = re.compile(r"`(lime_apt(?:\.\w+)+)`")
GUIDE_LINK = re.compile(r"user_guide\.md#([\w-]+)")


def _tab_titles() -> list[str]:
    """The full names of the views `main_window.py` puts into the tabs of a dataset, in their order
    (`_view_tabs.VIEW_TABS`; the tab shows a shorter title, the name is in its tooltip, issue #92),
    and the meta analysis page above the dataset list (issue #114)."""
    names = [tab.name for tab in VIEW_TABS]
    assert len(names) >= 13
    assert "tabs.add_view(views[spec.view], spec)" in MAIN_WINDOW, "main_window.py no longer adds the tabs from VIEW_TABS; adapt this test"
    # The page above the dataset list (issue #114) is documented like a tab.
    assert 'META_ENTRY_TEXT = "Meta analysis"' in MAIN_WINDOW
    return [*names, "Meta analysis"]


def _map_section(title: str) -> str:
    """The text of the map's section headed `## title`."""
    match = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", CODE_MAP, flags=re.MULTILINE | re.DOTALL)
    assert match, f"docs/code_map.md has no section '## {title}'"
    return match.group(1)


def _resolve(name: str):
    """The object a dotted name points to: the longest importable module, then attributes."""
    parts = name.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            found = importlib.import_module(".".join(parts[:cut]))
        except ModuleNotFoundError:
            continue
        for attribute in parts[cut:]:
            found = getattr(found, attribute)  # AttributeError: the name does not exist
        return found
    raise ModuleNotFoundError(name)


def _guide_anchors() -> set[str]:
    """The explicit anchors of the user guide (`<a id="...">`)."""
    return set(re.findall(r'<a id="([\w-]+)"></a>', GUIDE))


def test_every_tab_has_a_section_in_the_map_and_a_code_reference():
    titles = _tab_titles()
    assert set(titles) == set(CODE_REFERENCES), "tabs and `_code_references.CODE_REFERENCES` differ"
    for title in titles:
        _map_section(title)
        assert f"| {title} |" in _map_section("Overview"), f"'{title}' is missing from the overview table"


def test_every_name_in_the_map_exists():
    pytest.importorskip("PySide6")  # the map names views and workers of `lime_apt.app`
    names = sorted(set(DOTTED_NAME.findall(CODE_MAP)))
    assert len(names) > 80
    missing = []
    for name in names:
        try:
            _resolve(name)
        except (ModuleNotFoundError, AttributeError) as error:
            missing.append(f"{name}: {error}")
    assert not missing, "docs/code_map.md names things that do not exist:\n" + "\n".join(missing)


def test_every_guide_anchor_named_exists():
    anchors = _guide_anchors()
    assert {"multiplicity", "field", "statistics-local"} <= anchors
    named = set(GUIDE_LINK.findall(CODE_MAP)) | {entry.guide for entry in CODE_REFERENCES.values()}
    assert len(named) > 20
    assert named <= anchors, f"anchors that docs/user_guide.md does not have: {sorted(named - anchors)}"


@pytest.mark.parametrize("title", sorted(CODE_REFERENCES))
def test_the_code_reference_of_a_tab_exists_and_agrees_with_the_map(title):
    entry = CODE_REFERENCES[title]
    section = _map_section(title)
    for name in (*entry.computed_in, entry.reference):
        _resolve(name)
        assert f"`{name}`" in section, f"'{name}' of the tab's line is not in its section of the map"
    assert _resolve(entry.reference).__name__.startswith("lime_apt.reference.")
    row = next(line for line in _map_section("Overview").splitlines() if line.startswith(f"| {title} |"))
    assert f"(user_guide.md#{entry.guide})" in row, "the overview does not link the tab's chapter of the guide"
    line = entry.line()
    assert line.startswith("Computed in: lime_apt.analysis.")
    assert "; reference: lime_apt.reference." in line


def test_a_name_that_does_not_exist_is_caught():
    """Counter-check of `_resolve`: a module and an attribute that are not there both fail."""
    with pytest.raises(AttributeError):
        _resolve("lime_apt.analysis.correlation.saxey_histogramm")
    with pytest.raises(ModuleNotFoundError):
        _resolve("lime_apt_no_such_package.saxey")
    with pytest.raises(AttributeError):
        _resolve("lime_apt.reference.no_such_module")


def _view_class_of(title: str):
    """The view class the overview table of the map names for the tab `title`."""
    row = next(line for line in _map_section("Overview").splitlines() if line.startswith(f"| {title} |"))
    return _resolve(DOTTED_NAME.findall(row)[0])


@pytest.mark.parametrize("title", sorted(CODE_REFERENCES))
def test_the_explanation_card_of_a_tab_ends_with_its_code_reference(title):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from test_app import _close_widget

    QApplication.instance() or QApplication([])
    view = _view_class_of(title)()
    try:
        card = view._explanation_label
        line = CODE_REFERENCES[title].line()
        assert card.code_reference() == line
        assert card.has_details()
        card._apply_state(True)
        shown = re.sub(r"<[^>]+>", "", card._body_label.text())
        assert line in shown
        assert shown.rstrip().endswith(CODE_REFERENCES[title].guide_text()), "the link is not the last thing in the details"
        card.set_text("another summary", "other details")  # views replace their texts on a mode switch
        assert card.code_reference() == line
        assert "Computed in: lime_apt.analysis." in card._body_label.text()
    finally:
        _close_widget(view)


def test_the_split_events_section_has_a_code_reference_whose_names_exist():
    """The section "Events split across pulses" of the multiplicity tab has an explanation card of
    its own (issue #28); its line names existing things and the map names the same function."""
    from lime_apt.app._code_references import SPLIT_EVENTS_REFERENCE

    for name in (*SPLIT_EVENTS_REFERENCE.computed_in, SPLIT_EVENTS_REFERENCE.reference):
        _resolve(name)
        assert f"`{name}`" in CODE_MAP, name
    assert f"user_guide.md#{SPLIT_EVENTS_REFERENCE.guide}" in CODE_MAP
    assert f'<a id="{SPLIT_EVENTS_REFERENCE.guide}"></a>' in GUIDE
