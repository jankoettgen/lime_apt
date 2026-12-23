"""The column names, section names and keys of every export stay as frozen (issue #139).

The references, one file per plot and table, are in `tests/reference/export_schema/`; how they are
recorded and how to rewrite them after a meant change: `tests/export_schema.py`. One test per view,
so that each stays well below the faulthandler timeout (`faulthandler_timeout` in `pyproject.toml`).
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

import export_schema as es

from lime_apt.app._plot_export import EXPORT_FORMAT


def _compare(case: es.Case, collected: dict[str, dict]) -> list[str]:
    """The messages for every export of `case` that differs from its reference."""
    problems = []
    for name in sorted(set(collected) | set(es.references_of(case))):
        reference, actual = es.load_reference(name), collected.get(name)
        if reference != actual:
            problems.append(es.message(case.name, name, reference, actual))
    return problems


@pytest.mark.parametrize("case", es.CASES, ids=[case.name for case in es.CASES])
def test_the_exports_of_a_view_keep_their_column_names_and_keys(case, tmp_path):
    collected = es.collect(case, tmp_path)
    assert collected, case.name
    problems = _compare(case, collected)
    assert not problems, "\n\n".join(problems)


def test_every_view_with_an_export_has_a_case():
    """A new tab with a plot or table export needs a case in `tests/export_schema.py`."""
    import ast
    from pathlib import Path

    import lime_apt.app as app_package

    # A panel registers its plots for the view it sits in (their owner).
    panels = {"SplitEventsPanel": "MultiplicityView"}
    registering = set()
    for path in Path(app_package.__file__).parent.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for node in ast.parse(text).body:
            if isinstance(node, ast.ClassDef):
                source = ast.get_source_segment(text, node) or ""
                if "register_plot(" in source or "register_gl_plot(" in source or "open_table_export(" in source:
                    registering.add(panels.get(node.name, node.name))
    covered = {case.view_class for case in es.CASES}
    assert len(registering) >= 13, sorted(registering)
    assert registering - covered == set(), f"views whose exports no case records: {sorted(registering - covered)}"


def test_a_changed_axis_unit_fails_with_a_message_that_says_what_changed_and_what_to_do(tmp_path):
    """Counter-check: the mass spectrum's x axis in "u" instead of "Da" renames two columns of its
    data export; the comparison names them and points to the rule."""

    def renamed(folder):
        for snapshot in es._mass_spectrum(folder):
            snapshot.view._plot.setLabel("bottom", "m/n", units="u")
            yield snapshot
            return

    case = es.Case("MassSpectrumView", "MassSpectrumView", renamed)
    collected = es.collect(case, tmp_path)
    name = "MassSpectrumView__Mass_spectrum"
    assert collected[name]["data"]["columns"] == ["series", "x_low [u]", "x_high [u]", "y [ions]"]
    text = es.message(case.name, name, es.load_reference(name), collected[name])
    assert "The export schema of MassSpectrumView: Mass spectrum (state 'default') has changed:" in text
    assert "data, columns: removed ['x_low [Da]', 'x_high [Da]']; added ['x_low [u]', 'x_high [u]']" in text
    assert f"if this is meant, the export format becomes {EXPORT_FORMAT + 1}" in text
    assert "restore the label, unit or caption" in text and 'entry under "Export format"' in text
    assert "uv run python tests/export_schema.py --write MassSpectrumView" in text


def test_only_added_names_keep_the_export_format():
    reference = {"view": "V", "plot": "P", "state": "default", "export format": EXPORT_FORMAT,
                 "picture": {"sections": ["LIME"], "LIME": ["version"]}}  # fmt: skip
    actual = {**reference, "picture": {"sections": ["LIME"], "LIME": ["version", "new key"]}}
    text = es.message("V", "V__P", reference, actual)
    assert "picture, keys of [LIME]: added ['new key']" in text and "Only names were added." in text
    lines, only_added = es.differences(actual, reference)
    assert lines == ["picture, keys of [LIME]: removed ['new key']"] and not only_added


def test_a_missing_reference_and_a_vanished_export_are_named():
    actual = {"view": "V", "plot": "P", "state": "default", "export format": EXPORT_FORMAT}
    assert "has no reference" in es.message("V", "V__P", None, actual)
    assert "is no longer written" in es.message("V", "V__P", actual, None)


def test_a_changed_table_column_is_named_with_the_table_title():
    name = "MetaAnalysisView__table_Fit_parameters"
    reference = es.load_reference(name)
    assert reference["table title"] == "Fit parameters" and reference["state"] == "default"
    actual = {**reference, "table": {**reference["table"], "columns": [*reference["table"]["columns"], "new"]}}
    text = es.message("MetaAnalysisView", name, reference, actual)
    assert "The export schema of MetaAnalysisView: Fit parameters (state 'default') has changed:" in text
    assert "table, columns: added ['new']" in text and "Only names were added." in text
