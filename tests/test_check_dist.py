"""`packaging/check_dist.py`: the check of the frozen folder before the installer is built."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGING = ROOT / "packaging"


def _load():
    spec = importlib.util.spec_from_file_location("check_dist", PACKAGING / "check_dist.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cd = _load()


@pytest.fixture
def good(tmp_path, monkeypatch):
    dist = tmp_path / "dist" / "LIME"
    (dist / "licenses").mkdir(parents=True)
    (dist / "licenses" / "x.txt").write_text("x")
    (dist / "THIRD_PARTY_LICENSES.txt").write_text("x")
    (dist / "LIME.exe").write_bytes(b"MZ")  # its version resource: the one expected (issue #131)
    resource = cd.expected_version_resource()
    monkeypatch.setattr(cd, "read_version_resource", lambda _exe: dict(resource))
    (dist / "_internal").mkdir()
    (dist / "_internal" / "vcruntime140.dll").write_bytes(b"")
    (dist / "_internal" / "msvcp140.dll").write_bytes(b"")
    (dist / "_internal" / "lime_apt" / "user_guide").mkdir(parents=True)
    (dist / "_internal" / "lime_apt" / "user_guide" / "index.html").write_text("x")
    root = tmp_path / "repo"
    root.mkdir()
    (root / "LICENSE").write_text("x")
    (root / "NOTICE.txt").write_text("x")
    return dist, root


def test_a_complete_folder_passes(good):
    dist, root = good
    assert cd.check(dist, root) == []


def test_a_program_without_a_version_resource_is_reported(good, monkeypatch):
    dist, root = good
    monkeypatch.setattr(cd, "read_version_resource", lambda _exe: None)
    problems = cd.check(dist, root)
    assert len(problems) == 1 and "no version resource" in problems[0]


@pytest.mark.parametrize(("key", "wrong"), [("FileVersion", "0.0.1"), ("filevers", (0, 0, 1, 0)), ("LegalCopyright", "")])
def test_a_wrong_version_resource_is_reported(good, monkeypatch, key, wrong):
    dist, root = good
    resource = cd.expected_version_resource() | {key: wrong}
    monkeypatch.setattr(cd, "read_version_resource", lambda _exe: resource)
    problems = cd.check(dist, root)
    assert len(problems) == 1 and key in problems[0]


def test_a_folder_without_the_program_is_reported(good):
    dist, root = good
    (dist / "LIME.exe").unlink()
    problems = cd.check(dist, root)
    assert len(problems) == 1 and "LIME.exe is missing" in problems[0]


@pytest.mark.parametrize("relative", ["licenses", "THIRD_PARTY_LICENSES.txt"])
def test_missing_notices_are_reported(good, relative):
    import shutil

    dist, root = good
    target = dist / relative
    shutil.rmtree(target) if target.is_dir() else target.unlink()
    problems = cd.check(dist, root)
    assert problems and any(relative in p for p in problems)


def test_a_program_without_the_user_guide_is_reported(good):
    """Help -> User guide opens lime_apt/user_guide/index.html of the program (issue #118)."""
    dist, root = good
    (dist / "_internal" / "lime_apt" / "user_guide" / "index.html").unlink()
    problems = cd.check(dist, root)
    assert problems and any("user_guide" in p for p in problems)


def test_the_spec_takes_the_user_guide_into_the_program():
    spec = (ROOT / "packaging" / "lime.spec").read_text(encoding="utf-8")
    assert '"docs" / "user_guide"' in spec and '"lime_apt/user_guide"' in spec


@pytest.mark.parametrize(
    "name", ["msvcr100.dll", "MSVCR90.dll", "ucrtbase.dll", "api-ms-win-core-file-l1-1-0.dll",
             "freeglut.dll", "freeglut_x64.dll", "gle32.vc10.dll"],
)
def test_forbidden_libraries_are_reported_anywhere_in_the_folder(good, name):
    dist, root = good
    nested = dist / "_internal" / "OpenGL" / "DLLS"
    nested.mkdir(parents=True)
    (nested / name).write_bytes(b"")
    problems = cd.check(dist, root)
    assert len(problems) == 1 and name.lower() in problems[0].lower()


@pytest.mark.parametrize("name", ["LICENSE", "NOTICE.txt"])
def test_files_lime_iss_installs_from_the_repository_root_must_exist(good, name):
    dist, root = good
    (root / name).unlink()
    problems = cd.check(dist, root)
    assert len(problems) == 1 and name in problems[0]


def test_a_missing_folder_is_reported(tmp_path):
    assert cd.check(tmp_path / "nope", tmp_path)


def test_main_returns_the_exit_code(good, capsys):
    dist, _ = good
    (dist / "_internal" / "ucrtbase.dll").write_bytes(b"")
    assert cd.main(["check_dist.py", str(dist)]) == 1  # the real repository root has both files
    assert "ucrtbase.dll" in capsys.readouterr().err
    (dist / "_internal" / "ucrtbase.dll").unlink()
    assert cd.main(["check_dist.py", str(dist)]) == 0


def test_the_build_runs_the_check_before_self_test_and_setup():
    script = (PACKAGING / "build.ps1").read_text(encoding="utf-8")
    call = script.index("check_dist.py")
    assert call < script.index("if ($SelfTest)") < script.index("if ($Setup)")
    assert "$LASTEXITCODE" in script[call : call + 300]


def test_the_workflow_builds_through_the_script_that_checks():
    workflow = (ROOT / ".github" / "workflows" / "installer.yml").read_text(encoding="utf-8")
    assert "./packaging/build.ps1" in workflow and "-Setup" in workflow
    assert "check_dist.py" in workflow


def _sources(root: Path) -> Path:
    (root / "src" / "lime_apt").mkdir(parents=True)
    module = root / "src" / "lime_apt" / "x.py"
    module.write_text("x")
    (root / "pyproject.toml").write_text("x")
    return module


def _age(path: Path, seconds: float) -> None:
    import os
    import time

    stamp = time.time() - seconds
    os.utime(path, (stamp, stamp))


def test_a_build_newer_than_its_sources_is_not_stale(good):
    dist, root = good
    module = _sources(root)
    _age(module, 100)
    _age(root / "pyproject.toml", 100)
    assert cd.stale_sources(dist, root) == []


def test_a_source_changed_after_the_build_makes_it_stale_and_names_the_remedy(good):
    """Issue #153: a local build older than the sources failed the real check with a deviation that
    did not say why (the version resource of the old version, say)."""
    dist, root = good
    module = _sources(root)
    _age(dist / "LIME.exe", 100)
    (root / "src" / "lime_apt" / "__pycache__").mkdir()
    (root / "src" / "lime_apt" / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"")  # a cache does not count
    _age(root / "pyproject.toml", 200)
    assert cd.stale_sources(dist, root) == [module]
    message = cd.stale_message(dist, [module], root)
    assert message.startswith("dist is stale") and r"packaging\build.ps1 -SelfTest" in message
    assert str(Path("src/lime_apt/x.py")) in message


def test_main_says_that_a_failing_folder_is_stale(good, capsys, monkeypatch):
    dist, root = good
    module = _sources(root)
    _age(dist / "LIME.exe", 100)
    monkeypatch.setattr(cd, "ROOT", root)
    monkeypatch.setattr(cd, "stale_sources", lambda d, r=None: [module])
    monkeypatch.setattr(cd, "read_version_resource", lambda _exe: None)
    assert cd.main(["check_dist.py", str(dist)]) == 1
    err = capsys.readouterr().err
    assert "no version resource" in err and "dist is stale" in err and "build.ps1 -SelfTest" in err


def test_the_checks_of_the_real_dist_pass_if_there_is_one():
    """A local build whose check fails and that is older than the sources is reported as stale with
    the remedy (skipped: an old build is not a defect of the sources); a current one must pass."""
    dist = ROOT / "dist" / "LIME"
    if not (dist / "LIME.exe").is_file():
        pytest.skip("no local build in dist/LIME")
    problems = cd.check(dist)
    newer = cd.stale_sources(dist) if problems else []
    if newer:
        pytest.skip(f"{cd.stale_message(dist, newer)}; its check found: {'; '.join(problems)}")
    assert problems == []
