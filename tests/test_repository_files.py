"""The files a public repository needs besides the code (issue #146): CONTRIBUTING.md, SECURITY.md and
the issue templates. Checked are the points each must make, not its wording."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / ".github" / "ISSUE_TEMPLATE"


def _text(relative: str) -> str:
    return " ".join((ROOT / relative).read_text(encoding="utf-8").split())


def _front_matter(path: Path) -> dict[str, str]:
    match = re.match(r"---\n(.*?)\n---\n", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    assert match, f"{path.name} has no front matter"
    return dict(line.split(":", 1) for line in match.group(1).splitlines())


def test_contributing_says_how_to_set_up_check_test_and_commit():
    text = _text("CONTRIBUTING.md")
    for needed in (
        "uv sync --extra gui",
        "uv run python -m ruff check .",
        "uv run python -m pytest",
        "-m slow",
        "Refs #",
        "Closes #",
        "GPL-3.0-or-later",
        "bit-identical",
        "EXPORT_FORMAT",
        "CHANGELOG.md",
        "APT_TEST_DATA",
    ):
        assert needed in text, needed
    assert "measured data" in text and "unpublished results" in text


def test_security_names_private_vulnerability_reporting_and_no_address():
    text = _text("SECURITY.md")
    assert "Report a vulnerability" in text and "https://github.com/jankoettgen/lime_apt/security" in text
    assert "@" not in text


@pytest.mark.parametrize("name", ["bug_report.md", "feature_request.md"])
def test_each_issue_template_has_a_name_and_a_description(name):
    meta = _front_matter(TEMPLATES / name)
    assert meta["name"].strip() and meta["about"].strip()


def test_the_bug_template_asks_for_version_system_steps_and_a_checked_diagnostic_report():
    text = _text(".github/ISSUE_TEMPLATE/bug_report.md")
    for needed in ("Help → About LIME", "Windows", "Linux", "Steps", "Expected", "Actual", "Help → Save diagnostic report"):
        assert needed in text, needed
    assert "The report contains local paths and file names; check it before you attach it." in text


def test_blank_issues_stay_possible():
    yaml = pytest.importorskip("yaml")
    config = yaml.safe_load((TEMPLATES / "config.yml").read_text(encoding="utf-8"))
    assert config == {"blank_issues_enabled": True}
