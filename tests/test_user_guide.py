"""The user guide, `docs/user_guide.md` and its page `docs/user_guide/index.html` (issue #118).

- The committed page is what the source gives (`packaging/build_user_guide.py`); the build fails on
  a link without a target, an anchor given twice and a link to another file.
- Every anchor of the guide that is named anywhere -- in the code, the tests, the documents, the
  explanation cards (`CodeReference.guide`) -- exists.
- Every tab and the meta analysis have a chapter with the six subsections, headed by the title the
  program's link shows.
- Every picture the guide shows exists, at a width set by `packaging/guide_screenshots.py`, and every
  picture in `docs/user_guide/img/` is shown.
- Every chapter is written: no TODO marker is left (step 2f).
- Every file linked is one the public repository has, and no issue is linked (issue #145).
- Every setting a tab remembers is in the Settings table of its chapter.
- No dataset is named: a deny list of dataset numbers and sample names comes from a local
  configuration that is not committed (`config.local.toml`, `[user_guide] deny = [...]`), so that the
  test does not publish the names itself. Without it, that test is skipped.
"""

from __future__ import annotations

import re
import sys
import tomllib
import unicodedata
from pathlib import Path

import pytest

from lime_apt.app._view_tabs import VIEW_TABS

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "user_guide.md"
PAGE = ROOT / "docs" / "user_guide" / "index.html"
IMAGES = ROOT / "docs" / "user_guide" / "img"
GUIDE = SOURCE.read_text(encoding="utf-8")
LOCAL_CONFIG = ROOT / "config.local.toml"

ANCHOR = re.compile(r'<a id="([\w-]+)"></a>')
GUIDE_LINK = re.compile(r"user_guide\.md#([\w-]+)")
TODO = "TODO (#118)"
# The TODO markers still in the guide: none since every chapter is written (step 2f).
TODO_LIMIT = 0
SUBSECTIONS = ("what", "how", "settings", "reading", "method", "export")

# Per view, what each remembered setting (`tests/test_view_settings.py`, EXPECTED) is called in the
# first column of its chapter's Settings table (several settings of one row share its label).
SETTING_LABELS = {
    "FieldView": {
        "tolerance": "Tolerance", "events": "Events", "exclude_several": "Exclude events with several ions of this element",
        "background": "Background", "sideband_width_higher": "Higher peak, sideband width", "sideband_gap_higher": "Higher peak, gap",
        "sideband_width_lower": "Lower peak, sideband width", "sideband_gap_lower": "Lower peak, gap", "map_bin": "Map bin",
        "map_sections": "Map sections", "course_sections": "Course sections", "show": "Show", "colormap": "Map colors",
        "projection_view": "View", "projection_theta": "θ", "pixel_size": "Pixel",
    },
    "InterfaceView": {
        "mode": "Mode", "field": "Field", "voxel_size": "Voxel size", "threshold": "Threshold",
        "min_occupancy": "Minimum occupancy", "smooth": "Smooth", "smoothing_sigma": "Smoothing σ, plane mode",
        "iso_smoothing_sigma": "Smoothing σ, isosurface mode", "margin": "Margin to surface",
        "proxigram_quantities": "Proxigram quantities", "proxigram_bin_width": "Proxigram bin width",
        "proxigram_max_distance": "Maximum distance", "proxigram_min_ions": "Minimum ions per bin", "iso_show_volume": "Show PME volume",
        "show_direction": "Show direction", "opacity": "Opacity", "colormap": "Color scale", "fix_range": "Fix range to 0–1",
        "interpolation": "Interpolation", "show_axes": "Show axes", "grid": "Grid", "iso_side": "Features",
        "iso_min_feature_size": "Minimum feature size", "iso_exclude_cut_edge": "Leave out ions at cut edges",
        "iso_curve_per_feature": "One curve per feature",
        "profile": "Profile", "show_markers": "Show interface markers", "cylinder_x": "Center x, y, z",
        "cylinder_y": "Center x, y, z", "cylinder_z": "Center x, y, z", "cylinder_radius": "Radius",
        "cylinder_length": "Length", "cylinder_theta": "Axis θ, φ", "cylinder_phi": "Axis θ, φ",
    },
    "PmeVolumeView": {
        "quantity": "Quantity", "display": "Display", "voxel_size": "Voxel size", "min_occupancy": "Minimum occupancy",
        "colormap": "Color scale", "fix_range": "Fix range to 0–1", "fix_range_pmi": "Fix range to 0–1",
        "opacity": "Opacity", "interpolation": "Interpolation", "show_axes": "Show axes", "grid": "Grid",
        "profile_axis": "Profile axis", "profile_axis_2d": "Profile axis", "projection_view": "View", "projection_theta": "θ",
        "histogram_bin_width": "Bin width",
    },
    "MetaAnalysisView": {
        "pixel_size": "Pixel size", "projection_view": "View", "projection_theta": "θ",
        "min_occupancy_field": "Minimum per pixel", "min_occupancy_pme": "Minimum per pixel",
        "min_occupancy_pmi": "Minimum per pixel", "min_occupancy_composition": "Minimum per pixel",
        "x": "x", "y": "y", "error_bars": "Error bars", "local_points": "Local points", "color_by_on": "Color by",
        "color_by": "Color by", "colormap": "Color scale", "reverse_colormap": "Reverse", "legend_position": "Legend",
        "fit_linear": "Fits", "fit_quadratic": "Fits", "fit_cubic": "Fits", "fit_local_points": "Also to local points",
        "weighted": "Weighted", "error_bar_caps": "Caps", "local_points_color": "Local point color",
    },
    "SuccessionView": {
        "quantity": "Quantity", "show": "Show", "direction_difference": "Direction difference (A → B) − (B → A)",
        "min_single_events": "Minimum single events", "permutations": "Permutations", "all_events": "All events (slow)",
    },
    "CoevaporationView": {"multiplicity": "Multiplicity", "matrix_value": "Matrix value"},
    "PairCorrelationView": {
        "mode": "Mode", "window_multiple_events": "Window", "max_pulse_gap": "Maximum pulse gap N",
        "multiplicity": "Multiplicity", "bin_width": "Bin width", "log_y": "Logarithmic y-axis",
    },
    "CorrelationsView": {
        "mode": "Mode", "x_field": "x-axis", "y_field": "y-axis", "x_bins": "Bins (x-axis)",
        "y_bins": "Bins (y-axis)", "min_ions_per_bin": "Minimum ions per bin",
    },
    "SaxeyView": {"mode": "Mode", "colormap": "Color scale", "bin_width": "Bin width", "decay_tracks": "Show decay tracks"},
    "PulseStatisticsView": {"bin_width": "Bin width"},
    "DeadTimeView": {
        "multiplicity": "Multiplicity",
        "max_tof_diff": "Maximum ToF difference",
        "bins": "Bins",
        "log_color": "Logarithmic color scale",
    },
    "MassSpectrumView": {
        "x_axis": "x-axis",
        "bin_width": "Bin width (Da)",
        "bin_width_tof": "Bin width (ns)",
        "log_y": "Logarithmic y-axis",
    },
    "MultiplicityView": {
        "variant": "Variant",
        "efficiency_correction": "Correct for detection efficiency",
        "split_events/window": "Window",
        "dissociation_estimate": "Estimate PME without in-flight dissociation (slow)",
    },
}

sys.path.insert(0, str(ROOT / "packaging"))


def _anchors() -> list[str]:
    return ANCHOR.findall(GUIDE)


def _section(anchor: str, until: str) -> str:
    """The text of the guide from `<a id="anchor">` to `<a id="until">`."""
    start = GUIDE.index(f'<a id="{anchor}"></a>')
    return GUIDE[start:GUIDE.index(f'<a id="{until}"></a>', start)]


def test_the_committed_page_is_what_the_source_gives():
    pytest.importorskip("latex2mathml", reason="the dependency group 'docs' builds the page")
    import build_user_guide

    page = build_user_guide.build()
    assert PAGE.read_text(encoding="utf-8") == page, f"docs/user_guide/index.html is not current; run: {build_user_guide.COMMAND}"
    assert b"\r\n" not in PAGE.read_bytes()
    # Offline: nothing is loaded from elsewhere -- no script, no stylesheet or font, no remote picture.
    assert "<script" not in page and "<link" not in page and "@import" not in page and "url(" not in page
    assert not re.search(r'src="(?:https?:)?//', page)


def test_the_contents_list_the_chapters_and_a_tab_chapter_starts_with_links_to_its_parts():
    """The column on the left holds the chapters and appendices only; the parts of a tab's chapter are
    a line of links under its heading (added by the build, not in the Markdown)."""
    from lime_apt.app._code_references import CODE_REFERENCES

    page = PAGE.read_text(encoding="utf-8")
    nav = page.split("<nav>")[1].split("</nav>")[0]
    chapters = re.findall(r'<a id="([\w-]+)"></a>\n\n## ', GUIDE)
    assert re.findall(r'<li class="h2"><a href="#([\w-]+)">', nav) == chapters
    assert 'class="h3"' not in nav
    for reference in CODE_REFERENCES.values():
        heading = page.index(f'id="{reference.guide}"')
        parts = page.index('<p class="parts">', heading)
        assert parts < page.index("<h3", heading), f"{reference.guide}: no line of its parts under the heading"
        line = page[parts:page.index("</p>", parts)]
        assert re.findall(r'href="#([\w-]+)"', line) == [f"{reference.guide}-{key}" for key in SUBSECTIONS]


def test_the_build_refuses_a_link_without_a_target_an_anchor_twice_and_a_link_to_a_file():
    pytest.importorskip("latex2mathml", reason="the dependency group 'docs' builds the page")
    from build_user_guide import GuideError, render

    for broken in (
        '<a id="a"></a>\n\n## A\n\nSee [b](#b).\n',
        '<a id="a"></a>\n\n## A\n\n<a id="a"></a>\n\n## Again\n',
        '<a id="a"></a>\n\n## A\n\nSee [the map](code_map.md).\n',
    ):
        with pytest.raises(GuideError):
            render(broken)
    assert "<math" in render('<a id="a"></a>\n\n## A\n\n$x^2$ and $$\\frac{a}{b}$$\n')


def test_a_link_into_the_repository_goes_to_the_public_repository_at_one_base_url():
    """A study or test file is linked relative to `docs/` in the Markdown (so the link works in the
    repository too) and points to `REPOSITORY_FILES_URL` on the page; a missing target fails."""
    pytest.importorskip("latex2mathml", reason="the dependency group 'docs' builds the page")
    from build_user_guide import REPOSITORY_FILES_URL, GuideError, render

    assert REPOSITORY_FILES_URL.startswith("https://github.com/jankoettgen/lime_apt/blob/") and REPOSITORY_FILES_URL.endswith("/")
    page = render('<a id="a"></a>\n\n## A\n\nSee [the study](../studies/issue109_isosurface/README.md#part-2).\n')
    assert f'href="{REPOSITORY_FILES_URL}studies/issue109_isosurface/README.md#part-2"' in page
    with pytest.raises(GuideError, match="studies/no_such_study"):
        render('<a id="a"></a>\n\n## A\n\nSee [it](../studies/no_such_study/REPORT.md).\n')


def _outside_links(text: str) -> str:
    """`text` without its Markdown links (text and target)."""
    return re.sub(r"\[[^\]]*\]\([^)]*\)", "", text)


def test_studies_and_issues_are_named_only_as_links():
    """A reader of the page cannot open a path of the repository or look an issue up by number: a
    study is a link into the public repository, and an issue is not named (the issues are in the
    development repository, see below)."""
    rest = _outside_links(GUIDE.replace(TODO, ""))
    assert "studies/" not in rest, [line for line in rest.splitlines() if "studies/" in line]
    issues = [line for line in rest.splitlines() if re.search(r"(?<!track )#\d+\b", line)]  # "decay track #1" is a series
    assert not issues, issues


REFERENCES_ANCHOR = '<a id="appendix-citations"></a>'
REFERENCE_ENTRY = re.compile(r'^<a id="(ref-[\w-]+)"></a>(.+)$', re.MULTILINE)
REFERENCE_LINK = re.compile(r"\[([^\]]+)\]\(#(ref-[\w-]+)\)")
# Books without a DOI that was checked; every other entry has a DOI or a URL.
WITHOUT_DOI = {"ref-agresti-2013", "ref-cochran-1977", "ref-kish-1965"}


def _references() -> tuple[str, dict[str, str]]:
    body, found, listing = GUIDE.partition(REFERENCES_ANCHOR)
    assert found and "## Appendix L. References\n" in listing
    return body, dict(REFERENCE_ENTRY.findall(listing))


def test_no_citation_is_missing():
    assert "[citation needed" not in GUIDE
    assert "References still to be added" not in GUIDE


def test_every_citation_link_has_an_entry_and_every_entry_is_cited():
    body, entries = _references()
    cited = REFERENCE_LINK.findall(body)
    assert cited and {anchor for _, anchor in cited} == set(entries)
    for text, anchor in cited:
        entry = entries[anchor]
        surname = entry.split(",")[0]
        assert surname in text or ("AtomProbeLab" in text and "*AtomProbeLab*" in entry), (text, entry)
        year = re.search(r"\b(19|20)\d\d\b", text)
        assert not year or f"({year.group(0)})" in entry, (text, entry)


def test_the_references_are_alphabetical_and_can_be_found():
    _, entries = _references()
    surnames = [_without_accents(entry.split(",")[0]) for entry in entries.values()]
    assert surnames == sorted(surnames)
    for anchor, entry in entries.items():
        assert anchor in WITHOUT_DOI or "https://" in entry, entry
        if "doi.org" not in entry and "https://" in entry:
            assert "accessed 2026-12" in entry, entry


def test_the_co_evaporation_residual_is_called_standardized():
    assert "adjusted residual" not in _plain(GUIDE).lower().replace("*", "")
    reason = _plain(_section("coevaporation-residual", "coevaporation-statistic"))
    assert "standardized residual" in reason
    assert "estimated from the same data" in reason


def _without_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).casefold()


def _broken_link_texts(texts: list[str]) -> list[str]:
    """Link texts with a gap left by a formula dropped from them: two spaces, empty brackets, a bare
    `$`, or a space at either end."""
    gap = re.compile(r" {2}|\(\s*\)|\[\s*\]|\$")
    return [text for text in texts if gap.search(text) or text != text.strip()]


def test_a_link_to_a_heading_with_a_formula_keeps_the_formula_readable():
    """A link text copied from a heading with a formula ("The factor $(1-p)$ in the residual") once lost
    the formula and read "The factor  in the residual" (Appendix L). Checked in the Markdown and on
    the page, where a formula of the link text is MathML."""
    # A link text holds no "[": a half-open interval "$[a, b)$" before a link is not part of it.
    in_markdown = re.findall(r"\[([^\[\]]*)\]\(#[\w-]+\)", GUIDE)
    assert in_markdown and not _broken_link_texts(in_markdown), _broken_link_texts(in_markdown)
    page = PAGE.read_text(encoding="utf-8")
    on_page = [re.sub(r"<[^>]+>", "", text) for text in re.findall(r'<a href="#[\w-]+">(.*?)</a>', page, flags=re.DOTALL)]
    assert on_page and not _broken_link_texts(on_page), _broken_link_texts(on_page)

REPOSITORY_LINK = re.compile(r"\]\(\.\./([^)#\s]+)")


def test_every_file_linked_is_one_the_public_repository_has():
    """A link into the repository goes to a published file (`tests/public_files.py`, issue #145): not
    to a test on measured data (`tests/private/`), a study not published (named without a link and
    without results of real measurements, "study not yet published") or a development note."""
    from public_files import is_public

    linked = sorted(set(REPOSITORY_LINK.findall(GUIDE)))
    assert any(p.startswith("studies/") for p in linked) and any(p.startswith("tests/") for p in linked)
    assert not [p for p in linked if not is_public(p)], [p for p in linked if not is_public(p)]
    assert not [p for p in linked if not (ROOT / p).is_file()], [p for p in linked if not (ROOT / p).is_file()]


def test_no_issue_of_the_development_repository_is_linked():
    """The issues are in the development repository, which is not public (issue #145)."""
    assert not re.findall(r"https://github\.com/[^)\s]*/issues/", GUIDE)


MEASURED = re.compile(r"\bmeasured (data|datasets?|specimens?|alloys?|compounds?|series)\b", re.IGNORECASE)
# Parts of the guide whose sentences are not checked (anchor of the start, anchor of the end): none
# since chapters 12 to 15 are written (step 2f).
NOT_YET_CHECKED: tuple[tuple[str, str], ...] = ()
# Sentences on measured data with a number that are no result of a measurement, each with why.
MEASURED_WITH_NUMBER_ALLOWED = {
    # (a prefix of the sentence, as in the Markdown with its whitespace collapsed): why it may stay
    "On measured data, the study that prepared this page (study not yet published) drove the tabs Field and 3D volume":
        "the digit is the name of the tab 3D volume; the sentence names a check, not its result",
}


def _sentences(text: str) -> list[str]:
    """The sentences of `text`'s prose, whitespace collapsed (code blocks left out)."""
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    out = []
    for paragraph in re.split(r"\n\s*\n", text):
        if paragraph.startswith("    "):  # an indented code block
            continue
        for item in re.split(r"\n(?=\s*(?:[-*]|\d+\.)\s)", paragraph):  # every item of a list on its own
            flat = " ".join(item.split())
            out += re.split(r"(?<=[.!?])\s+(?=[A-Z*(\[\"`$])", flat)
    return out


def _checked_text() -> str:
    text = GUIDE
    for start, until in NOT_YET_CHECKED:
        text = text[: text.index(f'<a id="{start}"></a>')] + text[text.index(f'<a id="{until}"></a>'):]
    return text


def test_no_sentence_gives_a_number_from_measured_data():
    """Heuristic: no sentence on measured data (dataset, specimen, alloy, ...) holds a number. Results
    of measurements on real datasets are not published in this guide; a check on measured data is
    named without its result. Numbers from synthetic data and from the literature stay."""
    found = []
    for sentence in _sentences(_checked_text()):
        prose = re.sub(r"\]\([^)]*\)", "]", sentence)  # a link's target (a file name with digits) is no number
        allowed = any(sentence.startswith(prefix) for prefix in MEASURED_WITH_NUMBER_ALLOWED)
        if MEASURED.search(prose) and re.search(r"\d", prose) and not allowed:
            found.append(sentence[:160])
    assert not found, "sentences with a number from measured data:\n" + "\n".join(found)


def _plain(text: str) -> str:
    """`text` with its whitespace collapsed, so that a sentence wrapped in the Markdown is found."""
    return " ".join(text.split())


def test_the_error_messages_appendix_quotes_the_messages_of_the_start_the_3d_views_and_a_crash():
    """Appendix J quotes what LIME shows at a start Windows blocked, instead of a 3D image without
    OpenGL, and after a run that ended unexpectedly, as the code words it."""
    from lime_apt.app import _crash_log, _opengl, _startup_errors

    appendix = _plain(_section("errors", "appendix-screenshots"))
    blocked = _startup_errors.blocked_message(ImportError("x", name="MODULE", path="FILE"), "LOG")
    texts = [_startup_errors.DIALOG_TITLE, *blocked.split("\n\n")[:2], _opengl.NO_OPENGL_TEXT, _crash_log.STATUS_TEXT]
    missing = [text for text in texts if _plain(text) not in appendix]
    assert not missing, f"not quoted in Appendix J: {missing}"


# Menu entries and buttons of the program the guide names (as shown, without the "&" of the
# shortcut), with the source file that defines each: the list cannot outlive a renamed entry.
MENU_ENTRIES = {
    "&Open dataset...": "main_window.py",
    "&Recent files": "main_window.py",
    "Remove missing entries": "main_window.py",
    "Remove dataset": "main_window.py",
    "Select all": "species_selector_view.py",
    "Remove all": "species_selector_view.py",
    "&Light plot background": "main_window.py",
    "&User guide": "main_window.py",
    "Open &log folder": "main_window.py",
    "Save &diagnostic report…": "main_window.py",
    "&About LIME": "main_window.py",
    "Reset color range to auto": "_color_levels_common.py",
    "Reset y-axis range to auto": "detector_view.py",
    "Count this formula exactly": "unranged_tracks_section.py",
    "Copy for Excel (German)": "_table_copy.py",
    "Copy whole table": "_table_copy.py",
    "Export plot…": "_plot_export.py",
    "Export data…": "_plot_data.py",
}


def test_the_menu_entries_of_the_program_are_named_in_the_guide():
    app = ROOT / "src" / "lime_apt" / "app"
    for entry, source in MENU_ENTRIES.items():
        assert f'"{entry}"' in (app / source).read_text(encoding="utf-8"), f"{source} no longer has {entry!r}"
    missing = [entry for entry in MENU_ENTRIES if entry.replace("&", "") not in GUIDE]
    assert not missing, f"not named in the user guide: {missing}"


def test_the_glossary_has_the_central_terms_and_docs_glossary_points_to_it():
    glossary = _section("glossary", "errors")
    for term in ("PME", "PMI", "multiple event", "single event", "specimen", "ranged", "unranged", "charge state ratio (CSR)", "event", "multiplicity"):
        assert f"| {term}" in glossary or f"| **{term}**" in glossary, f"no glossary row for {term!r}"
    stub = (ROOT / "docs" / "glossary.md").read_text(encoding="utf-8")
    assert "user_guide.md#glossary" in stub and len(stub.splitlines()) < 60, "docs/glossary.md is not a stub pointing to the guide"


def test_every_anchor_named_anywhere_exists():
    anchors = set(_anchors())
    named: dict[str, set[str]] = {}
    files = [ROOT / "README.md", ROOT / "CHANGELOG.md"]
    for folder in ("src", "tests", "docs", "packaging"):
        files += [p for p in (ROOT / folder).rglob("*") if p.suffix in {".py", ".md"} and "__pycache__" not in p.parts]
    for path in files:
        for anchor in GUIDE_LINK.findall(path.read_text(encoding="utf-8")):
            named.setdefault(anchor, set()).add(path.relative_to(ROOT).as_posix())
    from lime_apt.app._code_references import CODE_REFERENCES, SPLIT_EVENTS_REFERENCE

    for reference in (*CODE_REFERENCES.values(), SPLIT_EVENTS_REFERENCE):
        named.setdefault(reference.guide, set()).add("CodeReference.guide")
    assert len(named) > 40
    missing = {anchor: sorted(where) for anchor, where in named.items() if anchor not in anchors}
    assert not missing, f"anchors that docs/user_guide.md does not have: {missing}"
    assert len(anchors) == len(_anchors()), "an anchor is given twice"


def test_every_tab_and_the_meta_analysis_have_a_chapter_with_the_six_subsections():
    from lime_apt.app._code_references import CODE_REFERENCES, SPLIT_EVENTS_REFERENCE
    from lime_apt.app._view_tabs import VIEW_TABS

    assert set(CODE_REFERENCES) == {tab.name for tab in VIEW_TABS} | {"Meta analysis"}
    chapters = [CODE_REFERENCES[tab.name].guide for tab in VIEW_TABS] + [CODE_REFERENCES["Meta analysis"].guide]
    positions = [GUIDE.index(f'<a id="{chapter}"></a>') for chapter in chapters]
    assert positions == sorted(positions), "the chapters are not in the order of the tabs"
    for title, reference in CODE_REFERENCES.items():
        heading = re.search(rf'<a id="{reference.guide}"></a>\n\n## (\d+)\. (.+)\n', GUIDE)
        assert heading, f"{title}: no chapter heading after the anchor {reference.guide}"
        assert heading.group(2) == reference.guide_title, f"{title}: the link says {reference.guide_title!r}"
        last = reference.guide
        for key in SUBSECTIONS:
            anchor = f"{reference.guide}-{key}"
            assert f'<a id="{anchor}"></a>\n\n### ' in GUIDE, f"{title}: no subsection {anchor}"
            assert GUIDE.index(f'<a id="{anchor}"></a>') > GUIDE.index(f'<a id="{last}"></a>'), f"{title}: {anchor} out of order"
            last = anchor
    split = re.search(rf'<a id="{SPLIT_EVENTS_REFERENCE.guide}"></a>\n\n#+ (.+)\n', GUIDE)
    assert split and split.group(1) == SPLIT_EVENTS_REFERENCE.guide_title


def test_no_todo_marker_is_left():
    """Every chapter is written (step 2f): no "TODO (#118)" and no other TODO in the guide; what is
    (missing citations: `test_no_citation_is_missing`)."""
    assert GUIDE.count(TODO) <= TODO_LIMIT == 0
    assert not re.search(r"\bTODO\b", GUIDE), [line for line in GUIDE.splitlines() if re.search(r"\bTODO\b", line)]


def test_the_dead_time_wedge_is_a_possibility_not_an_expectation():
    """Chapter 6 says the empty region *can* be wedge-shaped; a theoretical reason for it carries a
    citation (no reason without a source)."""
    chapter = _plain(_section("dead-time-evidence", "dead-time-export"))
    assert "is expected to be **wedge-shaped**" not in chapter
    assert "can be **wedge-shaped** rather than a sharp, distance-independent boundary" in chapter
    assert "This dependence on the distance is no artifact" not in chapter
    reason = chapter[chapter.index("A possible reason"):]
    assert "(#ref-meisenkothen-2015)" in reason[:200], "the read-out reason of the wedge has no citation"


def test_every_picture_shown_exists_and_every_picture_is_shown():
    shown = re.findall(r'<img src="user_guide/img/([\w-]+\.png)" width="([^"]*)"', GUIDE)
    assert shown and len(shown) == GUIDE.count("<img ")
    for name, width in shown:
        assert (IMAGES / name).is_file(), name
        assert width.isdigit(), f"{name}: width {width!r}; run packaging/guide_screenshots.py"
    assert {path.name for path in IMAGES.glob("*.png")} == {name for name, _ in shown}


@pytest.mark.parametrize("view", [*(tab.view for tab in VIEW_TABS), "MetaAnalysisView"])
def test_every_remembered_setting_is_in_the_settings_table_of_its_chapter(view):
    pytest.importorskip("PySide6")
    from test_view_settings import EXPECTED

    from lime_apt.app._code_references import CODE_REFERENCES
    from lime_apt.app._view_tabs import TAB_BY_VIEW

    if not EXPECTED[view]:
        return  # nothing remembered
    labels = SETTING_LABELS[view]
    assert set(labels) == EXPECTED[view], "SETTING_LABELS does not name every remembered setting"
    name = TAB_BY_VIEW[view].name if view in TAB_BY_VIEW else "Meta analysis"
    chapter = CODE_REFERENCES[name].guide
    table = _section(f"{chapter}-settings", f"{chapter}-reading")
    for key, label in labels.items():
        assert f"| **{label}**" in table, f"{key}: no row '{label}' in the Settings table of {chapter}"


def _normalized(text: str) -> str:
    """Sub- and superscript digits as plain ones, so that "Sb₂Te₃" is found as "Sb2Te3"."""
    return text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789"))


def test_no_dataset_is_named():
    if not LOCAL_CONFIG.is_file():
        pytest.skip("no config.local.toml with [user_guide] deny = [...] (not committed)")
    deny = tomllib.loads(LOCAL_CONFIG.read_text(encoding="utf-8")).get("user_guide", {}).get("deny", [])
    if not deny:
        pytest.skip("config.local.toml has no [user_guide] deny list")
    texts = {
        "docs/user_guide.md": GUIDE,
        "docs/methods.md": (ROOT / "docs" / "methods.md").read_text(encoding="utf-8"),
        "docs/user_guide/index.html": PAGE.read_text(encoding="utf-8"),
    }
    found = []
    for where, text in texts.items():
        plain = _normalized(text)
        for word in deny:
            for match in re.finditer(rf"(?<![^\W_]){re.escape(_normalized(word))}(?![^\W_])", plain, flags=re.IGNORECASE):
                line = plain.count("\n", 0, match.start()) + 1
                found.append(f"{where}:{line}: {word}")
    assert not found, "named in the user guide:\n" + "\n".join(found)


def test_the_guide_names_eposa_with_its_author_and_claims_no_rewrite_from_scratch():
    """LIME is a rebuild of EPOSA: the architecture appendix and the validation appendix name it and
    Jens Keutgen, and nowhere does the guide say that no code of it was carried over."""
    flat = " ".join(GUIDE.split())
    for anchor in ("architecture-why", "validation-legacy"):
        section = flat.split(f'<a id="{anchor}"></a>')[1].split('<a id="')[0]
        assert "EPOSA" in section and "Jens Keutgen" in section, anchor
    assert not re.search(r"not translated|LIME is not a port|derived and validated anew|from scratch", flat)
