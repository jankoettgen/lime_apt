"""`CITATION.cff` (issue #146): valid YAML with the fields of the Citation File Format 1.2.0, and the
version of `pyproject.toml`.

During development `pyproject.toml` has a `.dev` version (`0.24.0.dev0`) and `CITATION.cff` the
version it leads to (`0.24.0`). A release commit sets both to the release, and `date-released` to the
date of the release's entry in `CHANGELOG.md`; then this test compares that date too.
"""

from __future__ import annotations

import datetime
import re
import tomllib
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
CFF = ROOT / "CITATION.cff"
CONCEPT_DOI = "10.5281/zenodo.25579114"
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def _citation() -> dict:
    data = yaml.safe_load(CFF.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _orcid_is_valid(orcid: str) -> bool:
    """The check digit of an ORCID iD (ISO 7064 MOD 11-2)."""
    digits = orcid.removeprefix("https://orcid.org/").replace("-", "")
    total = 0
    for digit in digits[:-1]:
        total = (total + int(digit)) * 2
    check = (12 - total % 11) % 11
    return digits[-1] == ("X" if check == 10 else str(check))


def test_the_citation_file_has_the_required_fields():
    data = _citation()
    assert data["cff-version"] == "1.2.0"
    assert data["title"] == "LIME" and data["message"] and data["abstract"]
    assert data["type"] == "software"
    assert data["license"] == "GPL-3.0-or-later" == PROJECT["license"]["text"]
    assert data["repository-code"] == "https://github.com/jankoettgen/lime_apt"
    assert "doi" not in data  # a version's own DOI exists only after its release


def test_the_identifier_is_the_doi_of_all_versions():
    """The concept DOI of Zenodo, the same for every release, and the one the README's badge and
    "Citing LIME" give."""
    assert _citation()["identifiers"] == [{"type": "doi", "value": CONCEPT_DOI, "description": "All versions"}]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"(https://zenodo.org/badge/DOI/{CONCEPT_DOI}.svg)](https://doi.org/{CONCEPT_DOI})" in readme
    citing = readme.split("\n## Citing LIME\n")[1].split("\n## ")[0]
    assert f"(https://doi.org/{CONCEPT_DOI})" in citing


def test_the_authors_are_those_of_the_project_with_orcid_and_affiliation():
    authors = _citation()["authors"]
    assert [f"{a['given-names']} {a['family-names']}" for a in authors] == [a["name"] for a in PROJECT["authors"]]
    for author in authors:
        assert re.fullmatch(r"https://orcid\.org/\d{4}-\d{4}-\d{4}-\d{3}[\dX]", author["orcid"]), author
        assert _orcid_is_valid(author["orcid"]), author
        assert author["affiliation"] == "RWTH Aachen University, I. Institute of Physics (IA)"


def test_the_article_of_the_method_is_a_reference_not_the_preferred_citation():
    """The software is cited as itself (no `preferred-citation`); the article on the method stands
    under `references`, with the authors and title of the DOI's metadata."""
    data = _citation()
    assert "preferred-citation" not in data
    (article,) = data["references"]
    assert article["type"] == "article" and article["doi"] == "10.1002/advs.202600082"
    assert article["title"] == "Understanding and Designing Phase Change Materials: Insights From Atom Probe Tomography"
    names = [" ".join(filter(None, (a["given-names"], a.get("name-particle"), a["family-names"]))) for a in article["authors"]]
    assert names == ["Jan Köttgen", "Nils von den Driesch", "Alexander Pawlis", "Matthias Wuttig"]
    for author in article["authors"]:
        assert _orcid_is_valid(author["orcid"]), author
    assert article["journal"] == "Advanced Science" and article["year"] == 2026


def test_the_version_is_the_projects_without_its_dev_part():
    data = _citation()
    assert str(data["version"]) == re.sub(r"\.dev\d*$", "", PROJECT["version"])
    assert datetime.date.fromisoformat(str(data["date-released"]))


def test_a_release_cites_the_date_of_its_changelog_entry():
    version = PROJECT["version"]
    if ".dev" in version:
        pytest.skip(f"{version} is no release: date-released is set in the release commit")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    entry = re.search(rf"^## \[{re.escape(version)}\] - (\d{{4}}-\d{{2}}-\d{{2}})", changelog, re.MULTILINE)
    assert entry, f"no entry for {version} in CHANGELOG.md"
    assert str(_citation()["date-released"]) == entry.group(1)
