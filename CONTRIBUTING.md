# Contributing to LIME

Thank you for your interest in LIME. Bug reports, questions and suggestions are welcome as
[GitHub issues](https://github.com/jankoettgen/lime_apt/issues); for a change to the code, please
open an issue first, so that we can agree on what it should do before you spend time on it.

## Setup

LIME uses [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

```sh
git clone https://github.com/jankoettgen/lime_apt.git
cd lime_apt
uv sync --extra gui
```

This installs LIME with its graphical interface and the development tools (pytest, ruff) into a
local `.venv`. Run every tool through uv as a Python module, e.g. `uv run python -m pytest`, and
start the program with `uv run python -m lime_apt.app.main`.

## Checks

Before you open a pull request, both of these must pass:

```sh
uv run python -m ruff check .
uv run python -m pytest
```

- The tests need no measured data: they generate synthetic datasets with a known multiple-event
  structure and compare against small reference outputs in `tests/reference/`.
- Tests marked `slow` are deselected by default; `uv run python -m pytest -m slow` runs them.
- On Linux without a display, run the tests under a virtual X server, as the test workflow
  (`.github/workflows/tests.yml`) does:
  `QT_QPA_PLATFORM=xcb LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a -s "-screen 0 1920x1080x24" uv run python -m pytest`
  (packages `xvfb` and Mesa's OpenGL drivers; the workflow lists the xcb libraries Qt needs).
  Not `QT_QPA_PLATFORM=offscreen`: that platform has no OpenGL, so the 3D views and their tests
  fail, and its 800 x 800 screen is smaller than the windows the GUI tests build.
- A test that builds a widget deletes it again; a guard in `tests/conftest.py` fails a test that
  leaves a window, a thread or a timer behind.
- While you work on one file, run its own test file (`uv run python -m pytest tests/test_x.py`)
  and the whole suite before you commit.

## How a change is made

- **Results stay bit-identical**, or the change says why not. Atom probe results are compared
  across versions; a change that alters a number (a fix, a different algorithm) explains in its
  commit message and in `CHANGELOG.md` what changes and why, and its tests show the old and the new
  value.
- **A bug fix starts with a test** that fails without the fix.
- **Analysis code is separate from the interface.** `io/`, `core/` and `analysis/` hold the
  computations (pure functions: arrays in, arrays out); `app/` only calls them and shows the
  results. Work that takes longer than a moment runs in a background thread, and every view
  explains what it computes in its own text.
- **The export format.** Scripts read LIME's exports by the names of their keys and columns. Renaming
  or removing a key, column or section, or changing a unit or meaning, raises `EXPORT_FORMAT` in
  `src/lime_apt/app/_plot_export.py` by 1 and adds an entry under "Export format" in `CHANGELOG.md`
  (see appendix C of the [user guide](docs/user_guide.md#export-stability)); a new key or column
  does not. `tests/test_export_schema.py` fails on any change to the names and says what to do.
- **User-visible changes** go under "Unreleased" in `CHANGELOG.md`.
- **Documentation**, docstrings, comments and texts in the program are in English, with the terms
  of the user guide's glossary.

## Code conventions

The rules that comments in the code refer to.

- **Layers.** `io/`, `core/`, `analysis/` and `viz/` must work without the `gui` extra, so PySide6 and
  pyqtgraph are imported only inside `app/`. `app/` holds no analysis logic: it calls the functions
  of the lower layers and displays what they return; it does not repeat a computation that belongs
  there. Analysis functions are pure (arrays in, arrays out, no plotting, no file access).
- **Nothing slow on the main thread.** A computation that takes more than a fraction of a second,
  in particular reading a file and any analysis over more than a hundred thousand ions, runs in a
  `QThread` so the window does not freeze.
- **Every view and every control that is not self-explanatory has a short text** saying what it
  computes and what to watch out for. Users do not see docstrings.
- **Multiplicity convention.** In an `.epos` file `ipp` and `pslep` are recorded only on the first
  ion of a pulse; every further ion of that pulse has 0. `ipp` is the multiplicity of the event, not
  of the ion. `read_epos` recovers the per-ion multiplicity and the event of every ion and asserts
  that the result matches the record count; keep that assertion. A field recorded on first ions only
  (`pslep`) must be forward-filled over the event before it is binned or plotted: its raw zeros
  are "not recorded", not a pulse gap of 0, and binning them piles every multi-hit ion into one bin.
- **Memory.** Datasets have up to 100 million ions. Read with `np.memmap`, never load a file
  eagerly, write analyses so they run block-wise, and prefer `fast-histogram` to `np.histogram2d`.
  Store pairs as two `int32` index arrays and compute derived quantities on demand; never build a
  wide table with a row per pair. Control pairs of event mixing are walked in blocks
  (`EventMixingControl`) and dropped after counting, so peak memory does not grow with the number
  of mixes.
- **Detection efficiency belongs to the dataset**, never to a global setting: datasets of different
  instruments are compared in one session. An output that used the efficiency records its value,
  and a docstring of an analysis that the efficiency affects says so. The observed multiplicity is
  the binomially thinned true distribution, so figures from instruments of different efficiency are
  not comparable without correction.
- **Optional dependencies and scipy.** Import `scipy.stats` only where nothing smaller does: the
  chi-squared survival function is `scipy.special.gammaincc(df / 2, x / 2)`. Import a function
  from its public package first (`scipy.ndimage.gaussian_filter`) and fall back to its private
  submodule only on `ImportError`.
- **Qt object lifetime.** Connect a signal to a bound method of a `QObject`, not to a lambda or
  `functools.partial` that captures `self`: the connection holds the lambda, the sender holds the
  connection, and when the sender belongs to `self` that is a cycle through Qt that garbage
  collection cannot see. Where a slot needs data, take it from the object's state or from
  `self.sender()`. Do not queue a method of a widget with `QTimer.singleShot`; use a timer the
  widget owns (`QTimer(self)`, `setSingleShot(True)`), so it goes with the widget. A queued call
  that has to outlive the widget is a module-level function. A widget without a parent that is made
  visible becomes a window of its own, so create child widgets with their parent.
- **pyqtgraph and OpenGL.**
  - `clipToView` and downsampling do not work with `stepMode="center"` curves.
  - On a `ViewBox` with a locked aspect ratio call `setRange` before `setLimits`; the other way
    round leaves stale tick labels.
  - Do not give a widget a new size from its own `resizeEvent`; queue the change on a timer the
    widget owns.
  - A view's minimum size is the main window's minimum size; content of a fixed size goes into a
    `QScrollArea`.
  - Items that paint with a `QPainter` on the `GLViewWidget` during `paintGL` can draw nothing; use
    a normal Qt widget beside or over the view instead. pyqtgraph keeps a compiled shader program
    on the class or on the shared `ShaderProgram`, so an OpenGL item needs a program per context
    (`RodItem`, `ContextMeshItem`, `per_context_program`), and all 3D views stay in the main window.
  - `ColorBarItem.setLevels` during a drag moves the reference point of the drag; react on
    `sigLevelsChangeFinished`. Its `rounding` is also the minimum span between the two handles.
  - Non-finite values in the path of a `stepMode` curve can corrupt the heap; filter them first.
- **Tests with widgets.** A test that builds a view, window or other widget deletes it with
  `_close_widget` in a `try`/`finally`; that waits for running background threads, flushes only the
  widget's own deferred deletion (never `sendPostedEvents(None, ...)`) and collects garbage in the
  main thread. The leftover guard in `tests/conftest.py` fails a test that leaves a window, thread
  or timer behind. Do not `.show()` the whole `MainWindow` in a test; send the view a show event,
  or show one widget in a bare `QMainWindow` if a layout question needs a real window. Wait for a
  stable geometry before reading a pixel position or sending mouse events to a plot, send the
  events of a drag synchronously, and show a window whose size matters with `show_at`
  (`tests/gui_helpers.py`). A test that starts computations lets them finish before it deletes the
  view.
- **Filtered GUI test runs.** A `-k`-filtered run of `tests/test_app.py` can exit non-zero at
  interpreter shutdown, after every selected test printed `PASSED`, because of an OpenGL teardown
  crash; that is not a test failure.

## Commits

- One change per commit, with a message in English that says what changed and why.
- Name the issue: `Refs #12` while it is in progress, `Closes #12` in the commit that completes it.

## No measured data in contributions

Do not add measured data (`.epos`, `.pos`, `.rrng`, ...), unpublished results (numbers or figures
from your measurements), the names or run numbers of datasets, or local paths to the repository: not in code, tests,
comments, commit messages or issues. Tests use synthetic data. To try a change on your own datasets,
point the environment variable `APT_TEST_DATA` to their folder and keep those tests and their
results local (see "Test data" in the [README](README.md#test-data)).

## License

LIME is licensed under the GNU General Public License, version 3 or later (GPL-3.0-or-later, see
`LICENSE`). By contributing, you agree that your contribution is licensed under the same terms.
