# Building the Windows program and installer

LIME for Windows is a folder `dist\LIME` with `LIME.exe` (PyInstaller, onedir), packed into a
per-user installer `dist\LIME-<version>-setup.exe` (Inno Setup). Users need neither Python nor
administrator rights. The GitHub workflow `.github/workflows/installer.yml` does the same; see
below.

## Requirements

- Windows 10/11 x64, [uv](https://docs.astral.sh/uv/), git.
- For the installer: Inno Setup 6, e.g. `winget install JRSoftware.InnoSetup --scope user`
  (no administrator rights needed). `build.ps1` finds `ISCC.exe` in `%LOCALAPPDATA%\Programs`,
  `Program Files`, `PATH`, or wherever `$env:ISCC` points.

## Build

From the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -SelfTest -Setup
```

- Without switches: only `dist\LIME`. It installs the `gui` extra and the `freeze` dependency
  group (PyInstaller) into `.venv` and runs PyInstaller with `packaging\lime.spec`.
- `-SelfTest`: then runs `dist\LIME\LIME.exe --self-test` and fails unless it exits with 0. The
  self-test loads a synthetic dataset, lets every view compute, exports every plot and writes its
  progress into the log, `%LOCALAPPDATA%\lime-apt\lime-apt\logs\lime-apt.log`.
- Before that, always: `check_dist.py` checks the folder, among other things the version resource of
  `LIME.exe` (written by `lime.spec` from `pyproject.toml` and `_about.py`, `version_info.py`).
- `-AllowNoGl`: with `-SelfTest`, skip the 3D views instead of failing when there is no usable
  OpenGL. Only for the GitHub workflow (below); locally the 3D views are required.
- `-Setup`: then builds the installer with `packaging\lime.iss`.
- `-KeepUnused`: leaves the Qt modules and scipy parts LIME does not use in (only to compare
  sizes).

The build writes the commit it was built from into the program ("Help → About LIME"), with
`+dirty` if the working tree had uncommitted changes. Build from a clean checkout for anything
you hand out.

## What the spec leaves out

`lime.spec` excludes unused Qt modules, most of scipy (LIME uses `scipy.special` and
`scipy.ndimage`) and a few Qt plugins, from about 265 MB down to about 200 MB.
`tests/test_frozen_excludes.py` checks that nothing under `src/lime_apt` imports a module from the
exclude list. If a new import fails only in the frozen program, take the module out of `excludes`
in `lime.spec`.

## The installer

- Installs to `%LOCALAPPDATA%\Programs\LIME`, with a Start menu entry and, if chosen, a desktop
  shortcut. Uninstall from Settings → Apps.
- A newer setup replaces an installed version in place (same `AppId` in `lime.iss`; never change
  it). It deletes the old `_internal` folder first and closes a running LIME.
- Settings (registry, `HKCU\Software\lime-apt`) and logs (`%LOCALAPPDATA%\lime-apt`) stay when
  LIME is uninstalled.
- The setup is not code-signed, so SmartScreen warns when it was downloaded from the internet
  (see "Install on Windows" in the main README).

## GitHub Actions

`.github/workflows/installer.yml` runs on `windows-latest`:

- manually ("Actions → Windows installer → Run workflow"): the setup becomes an artifact of the
  run;
- on a pushed tag `v*`, only in the public repository `jankoettgen/lime_apt` (a tag in a fork or
  another copy builds nothing): the tag must match the version in `pyproject.toml`, and the setup is
  attached to the release of that tag, which is created as a draft if it does not exist yet.
  Beside it the workflow attaches `lime-apt-<version>-source.zip`, the source code of the tagged
  commit (`git archive`: every tracked file, in a folder `lime-apt-<version>/`; no dataset, no
  build output).

**The source code goes with the installer.** LIME is GPL-3.0-or-later: whoever receives the program
must be able to get its corresponding source. Wherever a setup is offered -- the GitHub release, the
institute server or any other place -- put the `lime-apt-<version>-source.zip` of the same release
beside it, and keep the two together when an older version is kept.

The actions are kept on their current major versions (checkout, setup-uv and upload-artifact all run
on Node 24 since the versions of 2026-12-02); check a new major version's breaking changes against the
inputs the workflow uses, and the workflow with `uvx --from actionlint-py actionlint`. setup-uv has
no moving major tag since v8, so the workflow names its full version (the newest from
`git ls-remote --tags https://github.com/astral-sh/setup-uv`); a reference that does not exist fails
the release run at its first step, which actionlint does not see.

The runner has no graphics card. The workflow runs the self-test with `QT_OPENGL=software`
(Qt's software OpenGL, `opengl32sw.dll`), which is enough for Qt's own widgets but not for the 3D
views: they draw through PyOpenGL, which always calls Windows' `opengl32.dll`. So the workflow
passes `-AllowNoGl` (`LIME.exe --self-test --allow-no-gl`): the self-test checks for usable OpenGL
≥ 2 before the 3D views and, without it, skips them with "3D views skipped: no OpenGL ≥ 2" in the
log and in the job summary; every other view must still pass. A local `build.ps1 -SelfTest`
does not pass that switch, so there the 3D views are required.
