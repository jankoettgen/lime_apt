# LIME

<img src="src/lime_apt/app/resources/logo.png" alt="LIME logo" width="200">

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25579114.svg)](https://doi.org/10.5281/zenodo.25579114)

LIME — "Lime Investigates Multiple Events" — is a Python toolkit for
multiple-event analysis of atom probe tomography data from `.epos` files:
multiplicity statistics (with a correction for finite detection
efficiency), composition and co-evaporation analysis, Saxey and generic
correlation histograms, a 3D PME volume, interface analysis (plane fit,
isosurfaces, cylinder profile), and detector dead-time and pair-correlation
analysis — see [Graphical interface](#graphical-interface) below for the
full set of views. LIME is a rebuild in Python of the EPOSA MATLAB application
(Keutgen et al., 2021).

## Status

LIME is developed further, and feedback is welcome (see [Support](#support)). The analyses are
tested on synthetic data with known results, and central results were also compared with EPOSA's on
measured data ([user guide, appendix E](docs/user_guide.md#validation)). Settings and the layout of the window may change from
one version to the next; [CHANGELOG.md](CHANGELOG.md) lists every change. The names of the keys and columns of the exports
are kept stable from 1.0 on, and every export states the version of its format
([user guide, appendix C](docs/user_guide.md#export-stability)).

## Install on Windows

No Python and no administrator rights needed.

1. Download `LIME-<version>-setup.exe` from the
   [releases page](https://github.com/jankoettgen/lime_apt/releases).
2. Run it. The setup is not code-signed, so Windows SmartScreen may first say
   "Windows protected your PC" ("Der Computer wurde durch Windows geschützt").
   Click **More info** (**Weitere Informationen**), then **Run anyway**
   (**Trotzdem ausführen**).
3. Start LIME from the Start menu.

If Smart App Control is on (Windows Security → App & browser control), it
can block the setup or LIME itself, without a "Run anyway". A block of one of
LIME's files is often temporary, so try once more. There is no switch for it in
LIME; if it stays, install [from the source code](#just-want-the-app) or
[open an issue](#support).

LIME installs into `%LOCALAPPDATA%\Programs\LIME`, for your user only. A newer
setup replaces the installed version; uninstall it from Settings → Apps. Your
settings and the log file stay when LIME is uninstalled. To build the
program and the setup yourself, see [`packaging/README.md`](packaging/README.md).

## Just want the app?

If you only want to use the graphical interface and have never used Python
before, here is everything you need. (On Windows the setup above is simpler.)

1. **Install uv.** uv is the tool this project uses to install itself and
   manage its dependencies; it does not require Python to already be
   installed — it downloads a matching Python version for you if needed.
   - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
   - macOS/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   - Other options: <https://docs.astral.sh/uv/getting-started/installation/>

2. **Get the code.**

   ```sh
   git clone https://github.com/jankoettgen/lime_apt.git
   cd lime_apt
   ```

3. **Install the app**, including the graphical interface:

   ```sh
   uv sync --extra gui
   ```

4. **Start it:**

   ```sh
   uv run python -m lime_apt.app.main
   ```

Later, to get updates, run these two commands again from inside the
`lime_apt` folder:

```sh
git pull
uv sync --extra gui
```

## Installation

Requires Python >=3.11 and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/jankoettgen/lime_apt.git
cd lime_apt
uv sync
```

`uv sync` installs the package and its dependencies (`numpy`, `fast-histogram`,
`matplotlib`, `scipy`) into a local `.venv`, plus `pytest`/`ruff` for
development. Run project commands as `uv run python ...` so they use that
environment.

The optional `gui` extra (`uv sync --extra gui`) adds `PySide6` and
`pyqtgraph` and a console entry point, `lime-apt-gui`, to start the
graphical interface. On a machine where a Windows application control policy
blocks venv console entry points, start it instead with
`uv run python -m lime_apt.app.main`.

## Usage

```python
from lime_apt.io.epos import read_epos
from lime_apt.analysis.multiplicity import multiplicity_statistics

data = read_epos("dataset.epos")
stats = multiplicity_statistics(data.mult, data.event)

print(f"{stats.n_ions} ions, {stats.n_events} events, PME = {stats.pme:.2%}")
```

## Graphical interface

Install the `gui` extra to add `PySide6` and `pyqtgraph`:

```sh
uv sync --extra gui
```

Then start it:

```sh
lime-apt-gui
```

or, on a machine where a Windows application control policy blocks venv
console entry points:

```sh
uv run python -m lime_apt.app.main
```

**Linux:** Qt's `xcb` platform plugin (X11, or XWayland in a Wayland session) needs the system
library `libxcb-cursor0` (Debian, Ubuntu, Pop!_OS: `sudo apt install libxcb-cursor0`); without
it the window does not open, and Qt reports `Could not load the Qt platform plugin "xcb"`. A
Wayland session uses the `wayland` plugin, which does not need it. To choose the plugin yourself,
set `QT_QPA_PLATFORM=wayland` or `QT_QPA_PLATFORM=xcb` before starting LIME.

Open one or more `.epos` files (with an optional `.rrng` range file) from the
File menu. The left column holds the dataset list and, below it, a species
selector for whichever dataset is currently selected: checkboxes to exclude
individual species from every species-aware view, without touching the
range file (a deselected species is treated exactly as if its ranges were
absent from it). Right-click a dataset (or select it and press Delete) to
remove it again. Each loaded dataset otherwise gets its own set of views:

- **Mass spectrum** — the 1D histogram over the mass-to-charge ratio or the raw time of flight
- **Composition** — PMI, mean fragment size, atomic composition in at.%, and the per-species ion distribution (requires a range file)
- **Multiplicity statistics** — ion- and event-based multiplicity distribution and PME, with an optional correction for finite detection efficiency (corrected distribution and PME with uncertainty; corrected counts that are not reliable or negative are marked), and a diagnosis of whether large bursts were written as two events in consecutive pulses; the tile "PME without in-flight dissociation" estimates the PME with the decays that happen in flight taken out (it uses the Saxey view's "Decay channels"), as an estimate with its systematics in the tooltip, not a measurement
- **Pulse statistics** — the pulse-gap histogram between consecutive events and the mean ion detection rate
- **Dead-time histogram** — detector distance vs. time-of-flight difference for ion pairs, optionally restricted to a range of multiplicities
- **Saxey correlation** — the 2D mass-pair correlation histogram and its significance against an event-mixing control. Dissociation analysis on top of it: decay tracks drawn on the map, and the table "Decay channels" with the excess of pairs on each channel's track and its significance against the control. Two searches find tracks that no channel in the table covers: one for a parent that is not in the range file, one for a fragment that is not ranged ("Search tracks with an unranged fragment"); their hits are suggestions of a formula, not identifications
- **Correlations** (called "Correlation histogram" up to 0.17.0) — a freely chosen 2D histogram of any two per-ion quantities (position, detector coordinates, multiplicity, pulse gap, voltage, mass, time of flight), or a PME profile against any one of those quantities, with a minimum-ions-per-bin filter
- **Pair correlation g(r)** — the detector-plane pair correlation function against an event-mixing control (ions of other multiple events of the same multiplicity), and distances within multiple events next to those between successive single hits
- **Co-evaporation** — observed vs. multinomial-expected species combinations for one multiplicity, as a table and, for multiplicity 2, a species-by-species residual/enrichment matrix (requires a range file)
- **Succession** — which species follows which in the next event, how soon (pulse gap, P(next pulse)) and how close on the detector (P(< 2 mm), P(< 5 mm)), as a predecessor-by-successor matrix of the excess over an order and a partner control (or z), optionally the direction difference (A → B) − (B → A), with the color scale centered on the baseline of successive events; a detail field beside the matrix gives the numbers of the cell under the mouse or of a cell held by a click, with both orders (requires a range file)
- **Field** — the electric field at the surface from the charge state ratios of an element (Tegg et al. 2024), per element and pair, never averaged: pairs offered by the range file with overlaps and "by tolerance" flagged, isotopes, event selection, optional sideband background, and the result as a table, along the measurement and over the detector (bins and bounds), with the spectrum around the pair, or as a map of the whole reconstruction seen from the top or from the side at any angle; a model value (Kingham, about ±15 %), differences are more reliable (requires a range file)
- **Interface analysis** — a scalar field (target species concentration or local PME) on a voxel grid, optionally Gaussian-smoothed, optionally restricted to a cuboid region, shown in 3D. Either a best-fit plane through the points where the field crosses a threshold, or the isosurface itself, split into features (listed in a table, exportable as PLY). Beside it the proxigram (the local PME, ion concentrations and element compositions with molecular ions decomposed into their atoms, several of them at once, against signed distance to the plane or to the selected features, with error bars taken over events), or a profile along the axis of a cylinder that you place and tilt freely, with markers where the axis crosses the isosurface
- **3D volume** — local PME (of all ions, one species or the unranged ions) or PMI (the probability of molecular ions, of the ranged ions) on a 3D voxel grid, with a 1D profile along one axis and a histogram of the voxel values, or as a 2D map projected from the top or the side

Above the dataset list, **Meta analysis** compares several measurements of a series (e.g.
different laser pulse energies): it loads its own `.epos` files one after the other, keeps only
their results (mean PME, PMI, the field of every charge state pair, decomposed composition, mean fragment
size, each with its error, and field, PME and PMI per pixel of the top view), takes metadata entered
by hand, and plots any two quantities against each other with the local values as point clouds,
colours by measurement or by a quantity, and linear, quadratic and cubic fits. A session is saved as
a `.limecompare` file; see [the user guide](docs/user_guide.md#meta-analysis-method).

Every plot can be exported on its own as PNG, SVG or PDF (right-click on it,
"Export plot…", or the button in its top right corner), with line width and
font size in points and the parameters it was made from embedded in the file
and written beside it; see [the user guide](docs/user_guide.md#getting-started-export). "Export data…" in the
same menu writes the data of a 2D plot as CSV ([details](docs/user_guide.md#export-data)). Every view
remembers its analysis settings, with a "Reset to defaults" button ([details](docs/user_guide.md#getting-started-remembered)),
and "Help → Open log folder" opens the folder of the log file.

**User guide:** [docs/user_guide.md](docs/user_guide.md), one chapter per tab: what it shows, how to
use it, every setting, how to read the result, the method behind it and the export. The program
opens it in the browser from **Help → User guide** (offline); **F1** opens the chapter of the tab in
view, and every tab's explanation ends with a link to its chapter.

Every view explains what it computes and what to watch out for; loading a
file and any analysis over more than a hundred thousand ions run off the GUI
thread, so the window stays responsive. A view computes when its tab is first
shown, not when the dataset is loaded; only the tab in view, and the views that
take under a second, compute at once. The long computations (Saxey, pair
correlation, succession, interface, 3D PME volume) run on several threads and
can be cancelled from the status bar; a setting changed while one runs starts
it again with the new value.

## Troubleshooting

If LIME uses too much memory or too many cores beside other programs, set the environment
variable `LIME_MAX_THREADS` to a whole number of at least 1 (e.g. `1`) to lower the number of
threads its long computations use (at most 8 otherwise; an invalid value is ignored and noted in
the log file). LIME already takes fewer threads when free memory is short: about 0.25 GiB each,
beside a reserve of 4 GiB, toward which the pages of a data file on a local drive count (not those
of a file on a network drive). The number it chose and why are in the log file ("Help → Open log
folder").

## Support

Questions, bug reports and suggestions go to the
[GitHub issues](https://github.com/jankoettgen/lime_apt/issues) of this repository, with a
template for bug reports and one for feature requests. For a bug, say which version you use (Help → About LIME) and what you did. A
diagnostic report (Help → Save diagnostic report…) helps; it contains local paths and file names,
so check it before you attach it.

To contribute code, see [CONTRIBUTING.md](CONTRIBUTING.md); to report a security problem privately,
see [SECURITY.md](SECURITY.md).

## Analyses

The analyses are in `lime_apt.analysis`, apart from the graphical interface. For every tab,
[docs/code_map.md](docs/code_map.md) names the functions that compute its numbers and, where there
is one, a short version of the analysis written to be read (`lime_apt.reference`). Each function's
docstring documents its assumptions and, where relevant, known limitations (e.g. the
independent-loss assumption behind the efficiency correction in `multiplicity`).

## Test data

The test suite needs no measured data: `uv run python -m pytest` runs on synthetic datasets that the
tests generate with a known multiple-event structure, and on small reference outputs tracked under
`tests/reference/`. Measured `.epos`/`.rrng` files are not part of this repository and must not be
added to it (`.gitignore` excludes them).

To run additional tests of your own on your own datasets, put the files in a folder and set the
environment variable `APT_TEST_DATA` to that folder; `tests/measured_data.py` finds them there
(there is no default folder) and skips a test, naming the missing file, when the variable is not
set or a file is not in the folder. Such tests stay local: do not commit them with the names of
your datasets or their results.

## Citing LIME

If you use LIME in your work, please cite the software with the metadata in
[CITATION.cff](CITATION.cff) (on GitHub: "Cite this repository"). The DOI
[10.5281/zenodo.25579114](https://doi.org/10.5281/zenodo.25579114) stands for LIME in general, all
versions. For the version you used, cite that version's own DOI, given on its Zenodo page (1.0.0:
[10.5281/zenodo.25579115](https://doi.org/10.5281/zenodo.25579115)). The methods behind the multiple-event
analysis are described in J. Köttgen et al., *Advanced Science* (2026),
[doi:10.1002/advs.202600082](https://doi.org/10.1002/advs.202600082); cite that article for the
methods, and the software for the program that computed your results.

## License

Copyright (C) 2018–2026 RWTH Aachen University, I. Institute of Physics (IA). Authors: Jan Köttgen, Jens Keutgen.
LIME is a rebuild of EPOSA (Jens Keutgen); EPOSA takes code from AtomProbeLab (Copyright (C) 2016,
2017, 2019, 2020 Andrew J. London, GPL-3.0-or-later) and is therefore under the GPL-3.0-or-later as
well.

LIME is a derived work and uses the same license: GPL-3.0-or-later (see `LICENSE`).

The installer puts `NOTICE.txt` beside `LICENSE`: the license in one sentence and where
feedback to the developers goes.

The logo (`src/lime_apt/app/resources/logo.png`) is excluded from this
license: it is licensed separately from the GPL code. Logo: Elias Hildebrand,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Acknowledgements

LIME is a rebuild of EPOSA, a MATLAB application for multi-hit analysis of atom
probe tomography data written by Jens Keutgen at RWTH Aachen University. The
analyses implemented here follow the methods established in that application.

EPOSA takes code from AtomProbeLab by Andrew J. London (Copyright (C) 2016, 2017, 2019,
2020 Andrew J. London, GPL-3.0-or-later) and is therefore under the GPL-3.0-or-later as well.
Parts of LIME go back to AtomProbeLab through EPOSA, in particular the handling of range files
and the approach to peak overlap deconvolution. LIME is under the same license.

The logo was designed by Elias Hildebrand. It is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
separately from the GPL code, and therefore excluded from this project's
GPL-3.0-or-later license, under which the rest of this repository's content
is available. The About dialog shows it with the credit "Logo: Elias
Hildebrand, CC BY 4.0".

Plot exports fall back to the font Carlito (© 2013 The Carlito Project
Authors, SIL Open Font License 1.1, see
`src/lime_apt/app/resources/fonts/OFL.txt`) where Calibri is not installed;
it ships with LIME and is likewise excluded from the GPL.
