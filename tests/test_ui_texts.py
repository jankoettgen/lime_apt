"""The texts of the program -- explanation cards, tooltips, messages -- point users to the user guide,
never to a file of the code or of the repository (issue #118).

A user of the program has neither `CLAUDE.md` nor `studies/`, `docs/methods.md` or a source file; a
text that says "see CLAUDE.md, ..." sends them nowhere. The user guide is shipped with the program
(Help > User guide, F1, the link of every card), so a text names its chapter and section instead:
`user guide: <chapter>, "<section>"`.

Checked are all string constants of `src/lime_apt` that are not docstrings, with implicit
concatenation already joined (the AST holds `"see CLAUDE" ".md"` as one constant): a reference split
over two source lines is found as well. Docstrings and comments are for the code's readers and may
name any file.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "lime_apt"

# A file of the repository or of the code: CLAUDE.md, the studies, the documents other than the user
# guide, any Markdown or Python file named by its name.
INTERNAL = re.compile(
    r"CLAUDE\.md"
    r"|\bstudies/"
    r"|\bdocs/(?!user_guide\.md)"
    r"|\b(?!user_guide\.md\b)[\w-]+(?:\.[\w-]+)*\.md\b"
    r"|\b[\w-]+\.py\b"
)


def _docstrings(tree: ast.AST) -> set[int]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                found.add(id(first.value))
    return found


def internal_references(text: str) -> list[str]:
    """The references to internal files in `text`."""
    return [match.group(0) for match in INTERNAL.finditer(text)]


def _texts(path: Path):
    """(line, text) of every string constant of the module at `path` that is not a docstring."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    docstrings = _docstrings(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            yield node.lineno, node.value


def test_the_pattern_finds_internal_files_and_leaves_the_user_guide():
    assert internal_references('see CLAUDE.md, "Instrument metadata"') == ["CLAUDE.md"]
    assert internal_references("the study studies/dissociation/REPORT.de.md") == ["studies/", "REPORT.de.md"]
    assert internal_references("see docs/methods.md") == ["docs/", "methods.md"]
    assert internal_references("See pme_volume_view.py's own copy") == ["pme_volume_view.py"]
    assert internal_references('user guide: Co-evaporation, "Reading the result"') == []
    assert internal_references("docs/user_guide.md#saxey-significance") == []
    assert internal_references("0.80 for a LEAP 5000 XS, m/n in Da, 2.5 mm") == []


def test_a_reference_split_over_two_source_lines_is_one_constant(tmp_path):
    module = tmp_path / "split.py"
    module.write_text('def f():\n    """A docstring may name CLAUDE.md."""\n    return ("see CLAUDE"\n            ".md, here")\n', encoding="utf-8")
    texts = [text for _, text in _texts(module)]
    assert texts == ["see CLAUDE.md, here"]


def test_no_text_of_the_program_points_to_an_internal_file():
    found = []
    for path in sorted(SOURCE.rglob("*.py")):
        for line, text in _texts(path):
            for reference in internal_references(text):
                found.append(f"{path.relative_to(ROOT).as_posix()}:{line}: {reference!r} in {text[:120]!r}")
    assert not found, "texts that point to a file users do not have (name the user guide's chapter instead):\n" + "\n".join(found)


# --- no results of measurements, no legacy program, menu entries named as they are (issue #128) ---------

# The heuristic of the user guide (`test_user_guide.MEASURED`: a sentence on measured data with a
# number), and for the program's texts also a sentence on one particular kind of specimen or dataset
# ("on a layered specimen it is lower in the outer 2-4 nm", the tooltip of "Margin to surface" up to
# 0.21): the guide's pattern alone found nothing in the texts of the program. Size and kind words that
# describe no particular specimen ("on a large dataset", "a synthetic dataset") do not count.
PARTICULAR = re.compile(
    r"\b(?:on|in|of|for) (?:a|one) (?!(?:synthetic|large|small|big|typical|single|given|whole|new|second|real)\b)"
    r"[\w-]+ (?:specimens?|datasets?|samples?|alloys?)\b",
    re.IGNORECASE,
)
# Where the program may name the program it grew out of: the About dialog (the licenses are files).
LEGACY_NAME_ALLOWED = {"src/lime_apt/app/_about.py"}


def _finding(sentence: str) -> bool:
    from test_user_guide import MEASURED

    return bool((MEASURED.search(sentence) or PARTICULAR.search(sentence)) and re.search(r"\d", sentence))


def test_the_finding_pattern_catches_a_result_on_a_particular_specimen_and_leaves_general_sentences():
    assert _finding("The local PME of the outer shell can differ (on a layered specimen it is lower in the outer 2-4 nm).")
    assert _finding("On measured data the field was 23 V/nm.")
    assert not _finding("For speed every candidate at 3 sigma is counted exactly (on a large dataset several GB).")
    assert not _finding("On a layered specimen the outer shell can differ.")  # no number: no result
    assert not _finding("0: all voxels count.")


def test_no_text_of_the_program_gives_a_number_from_measured_data():
    """Results of measurements on real datasets are not published in the program's texts either (as in
    the user guide): a tooltip or explanation says what to watch out for, not what one dataset gave."""
    from test_user_guide import _sentences

    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}: {sentence[:160]!r}"
        for path in sorted(SOURCE.rglob("*.py"))
        for line, text in _texts(path)
        for sentence in _sentences(text)
        if _finding(sentence)
    ]
    assert not found, "texts with a number from measured data:\n" + "\n".join(found)


def test_the_legacy_program_is_named_only_in_the_about_dialog():
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}: {text[:120]!r}"
        for path in sorted(SOURCE.rglob("*.py"))
        if path.relative_to(ROOT).as_posix() not in LEGACY_NAME_ALLOWED
        for line, text in _texts(path)
        if "EPOSA" in text
    ]
    assert not found, "texts that name the legacy program outside About:\n" + "\n".join(found)
    about = (SOURCE / "app" / "_about.py").read_text(encoding="utf-8")
    assert "EPOSA" in about  # counter-probe: the name is found where it is


def test_a_text_that_quotes_a_menu_entry_of_the_color_bar_quotes_it_as_it_is():
    """The tooltip of "Fix range to 0–1" named "Reset color range to data"; the entry is "... to auto"."""
    entries = set()
    for path in sorted(SOURCE.rglob("*.py")):
        entries |= set(re.findall(r'addAction\(\s*"([^"]+)"', path.read_text(encoding="utf-8")))
    assert "Reset color range to auto" in entries
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}: {quoted!r}"
        for path in sorted(SOURCE.rglob("*.py"))
        for line, text in _texts(path)
        for quoted in re.findall(r'"(Reset color range[^"]*)"', " ".join(text.split()))
        if quoted not in entries
    ]
    assert not found, "menu entries quoted under a name they do not have:\n" + "\n".join(found)
