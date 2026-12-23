"""The release workflow (`.github/workflows/installer.yml`, issue #128): the source code goes with the
installer, and the actions are not older than the major versions checked to run on Node 24.

The workflow itself runs only on GitHub, at a release; these tests read its text. A change to it is
checked with `uvx --from actionlint-py actionlint` (packaging/README.md).
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = (ROOT / ".github" / "workflows" / "installer.yml").read_text(encoding="utf-8")

# The major versions checked on 2026-12-02 (all on Node 24; GitHub warned that Node 20 is deprecated).
AT_LEAST = {"actions/checkout": 7, "astral-sh/setup-uv": 10, "actions/upload-artifact": 7}


def test_every_action_is_on_a_major_version_that_runs_on_node_24():
    used = re.findall(r"uses:\s*([\w.-]+/[\w.-]+)@v(\d+)", WORKFLOW)
    assert {name for name, _ in used} == set(AT_LEAST), used
    for name, major in used:
        assert int(major) >= AT_LEAST[name], f"{name}@v{major}"



def test_setup_uv_names_a_full_version_as_it_has_no_major_tag():
    """astral-sh/setup-uv publishes no moving major tag since v8 (only v8.0.0 ... v10.4.1 and on, checked
    with `git ls-remote --tags` on 2026-12-02): `@v10` does not resolve, and the release run would fail
    at its first step."""
    (ref,) = re.findall(r"uses:\s*astral-sh/setup-uv@(\S+)", WORKFLOW)
    assert re.fullmatch(r"v\d+\.\d+\.\d+", ref), ref

def test_a_tag_attaches_the_source_code_of_its_commit_beside_the_setup():
    assert re.search(r'git archive --format=zip --prefix="lime-apt-\$version/" -o \$zip "\$\{\{ github\.sha \}\}"', WORKFLOW)
    assert '$zip = "lime-apt-$version-source.zip"' in WORKFLOW
    upload = next(line for line in WORKFLOW.splitlines() if "gh release upload" in line)
    assert "steps.build.outputs.setup" in upload and "steps.source.outputs.zip" in upload
    step = WORKFLOW[WORKFLOW.index("- name: Source code of the tag"):]
    assert "if: startsWith(github.ref, 'refs/tags/v')" in step.split("run:")[0]
    readme = (ROOT / "packaging" / "README.md").read_text(encoding="utf-8")
    assert "lime-apt-<version>-source.zip" in readme and "institute server" in readme


def test_only_the_public_repository_builds_a_release_on_a_tag():
    """Issue #146: installers and source archives come only from the public repository, whose files
    are all public; in another one (the development repository, a fork) a tag builds nothing, a
    manual run still makes the setup an artifact."""
    job = WORKFLOW[WORKFLOW.index("  installer:"):]
    condition = re.search(r"^    if: (.+)$", job, flags=re.MULTILINE)
    assert condition, "the job has no condition"
    assert condition.group(1) == "github.event_name == 'workflow_dispatch' || github.repository == 'jankoettgen/lime_apt'"
    readme = " ".join((ROOT / "packaging" / "README.md").read_text(encoding="utf-8").split())
    assert "only in the public repository" in readme
