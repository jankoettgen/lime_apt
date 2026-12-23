"""README and the Interface tab's tooltip follow the program (issue #140)."""

import re
from pathlib import Path

from lime_apt.app._view_tabs import TAB_BY_VIEW, VIEW_TABS

README = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")


def _graphical_interface_section() -> str:
    match = re.search(r"^## Graphical interface\n(.*?)(?=^## |\Z)", README, flags=re.MULTILINE | re.DOTALL)
    assert match, "README.md has no section '## Graphical interface'"
    return match.group(1)


def test_the_readme_lists_every_tab_in_the_order_of_the_program():
    listed = re.findall(r"^- \*\*(.+?)\*\*", _graphical_interface_section(), flags=re.MULTILINE)
    assert listed == [tab.name for tab in VIEW_TABS]


def test_the_interface_tooltip_covers_plane_isosurface_and_cylinder():
    tooltip = TAB_BY_VIEW["InterfaceView"].tooltip.lower()
    for word in ("plane", "isosurface", "cylinder"):
        assert word in tooltip


def _section(title: str) -> str:
    match = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", README, flags=re.MULTILINE | re.DOTALL)
    assert match, f"README.md has no section '## {title}'"
    return match.group(1)


def test_the_readme_says_how_to_cite_the_status_support_and_test_data():
    """Issue #146: what a public repository's README needs."""
    citing = _section("Citing LIME")
    assert "(CITATION.cff)" in citing and "https://doi.org/10.1002/advs.202600082" in citing
    status = _section("Status")
    assert "feedback is welcome" in status and "pre-release" not in status  # neutral about the version (#153)
    support = _section("Support")
    assert "https://github.com/jankoettgen/lime_apt/issues" in support and "Help → About LIME" in support
    assert "Save diagnostic report" in support and "check it before you attach it" in support
    test_data = _section("Test data")
    assert "APT_TEST_DATA" in test_data and "no measured data" in test_data
    assert "lab server" not in README
