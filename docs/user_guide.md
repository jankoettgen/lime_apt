# LIME user guide

<a id="about"></a>

## About this guide

This guide explains LIME tab by tab: what each tab shows, how to use it, every setting, how to
read the result, the method behind it and what an export contains. Chapter 1 is a short tour of the
program; chapters 2 to 14 follow the tabs of a dataset in their order, chapter 15 the meta analysis
above the dataset list. The appendices collect what several tabs share: the error calculation over
events, the control groups, the details of an export, the file formats, validation, the
architecture of the program, and the references.

The program opens this guide from **Help → User guide**; **F1** opens the chapter of the tab you are
looking at, and the explanation card at the top of every tab ends with a link to its chapter.

The method sections also serve as a basis for the methods section of a paper. The statistical
procedures are standard and documented in the literature (cluster samples and design effect,
Pearson and standardized residuals, bootstrap). Sources are cited by author and year and listed in
[References](#appendix-citations).
A test named in the text is a link into the program's public repository, and so is a study published
with the program; a study not yet published is named without a link. The sentence that names a study
says what was checked and how, not what the study found on real datasets. The guide gives no
results of measurements on real datasets: a check on measured data is named without its result,
and a warning drawn from one is given as general advice.

Every picture in this guide is taken of the program running on a synthetic dataset
([About the screenshots](#appendix-screenshots)); no number in it is a result of a measurement.

<a id="getting-started"></a>

## 1. Getting started

<a id="getting-started-installation"></a>

### 1.1 Installation

**On Windows.** No Python and no administrator rights are needed.

1. Download `LIME-<version>-setup.exe` from the
   [releases page](https://github.com/jankoettgen/lime_apt/releases) of the program.
2. Run it. The setup is not code-signed, so Windows SmartScreen may first say "Windows protected
   your PC" ("Der Computer wurde durch Windows geschützt"). Click **More info** (**Weitere
   Informationen**), then **Run anyway** (**Trotzdem ausführen**).
3. Start LIME from the Start menu.

LIME installs into `%LOCALAPPDATA%\Programs\LIME`, for your user only. A newer setup replaces the
installed version; uninstall it from Settings → Apps. Your settings and the log file stay when
LIME is uninstalled.

**When Windows blocks LIME.** Smart App Control (Windows Security → App & browser control) can block
the setup or one of LIME's program files, without a "Run anyway". A block at the start ends with
the message "LIME could not start", which names the blocked file ([Error messages](#errors)). Such
a block is often temporary: starting LIME again usually works. There is no switch for it in LIME;
if it stays, run LIME from the source code (below) or
[open an issue](https://github.com/jankoettgen/lime_apt/issues).

**From the source code, for developers.** With Python 3.11 or newer and
[uv](https://docs.astral.sh/uv/):

    git clone https://github.com/jankoettgen/lime_apt.git
    cd lime_apt
    uv sync --extra gui
    uv run python -m lime_apt.app.main

`git pull` and `uv sync --extra gui` again get a newer version. Start LIME with
`uv run python -m lime_apt.app.main` rather than the console command `lime-apt-gui`, which a Windows
application control policy can block. If LIME uses too much memory or too many cores beside other
programs, the environment variable `LIME_MAX_THREADS` (a whole number of at least 1) lowers the
number of threads of its long computations (at most 8 otherwise); LIME already takes fewer when
free memory is short, and the log says how many it chose and why. On Linux LIME follows the
desktop's light or dark mode through the desktop portal (`QT_QPA_PLATFORMTHEME=xdgdesktopportal`,
set when the variable is unset or names a theme PySide6 does not have); setting
`QT_QPA_PLATFORMTHEME=gtk3` before the start overrides it.

**Checking an installation: `--self-test`.** Started with `--self-test`, LIME opens no window: it
writes a small synthetic dataset into a temporary folder, loads it as **File → Open dataset...**
does, lets every tab compute, exports every plot (PNG and CSV, a 3D view as PNG) into the same
folder and checks that the export font and the tab icons load. It uses settings of its own in a
temporary folder, so it neither reads nor changes yours (recent files, window layout, tab
settings). Its result is the exit code, 0 if everything worked and 1 if not; what it did is in the
log file ([Log file](#getting-started-log)). In PowerShell:

    $p = Start-Process "$env:LOCALAPPDATA\Programs\LIME\LIME.exe" -ArgumentList "--self-test" -Wait -PassThru
    $p.ExitCode

From the source code: `uv run python -m lime_apt.app.main --self-test`. The 3D views need OpenGL 2
or newer; without it (Remote Desktop, a virtual machine, a computer without a graphics card) the
self-test fails. `--allow-no-gl` beside `--self-test` skips the 3D views instead, with the line
"3D views skipped: no OpenGL ≥ 2" in the log, and everything else must still pass; the build
server of the program, which has no graphics card, uses it.

<a id="getting-started-loading"></a>

### 1.2 Loading data

**File → Open dataset...** asks for two files, one after the other:

1. the `.epos` file ("Open .epos file");
2. its range file ("Open .rrng range file (optional, Cancel to skip)"). Without one, the tabs that
   need species say so: the composition, the ranges of the mass spectrum, the PMI and every
   selection by species stay empty or grayed out.

Each dialog starts in the folder of the last file of its kind. While the dataset loads, the status
bar says "Loading <name>..." and the spinner beside it turns, and **Open dataset...** and **Recent
files** wait. Once it is loaded, the dataset appears in the list on the left with its tabs on the
right. A file that cannot be read gives "Failed to load dataset: <reason>" in the status bar, where it
stays until the next message. The `.epos` file is checked as it is read: its multiplicities must
add up to its number of ions ([The .epos file](#file-formats-epos)). Several datasets can be loaded
at a time, each with its own tabs.

**File → Recent files** lists the last eight files, each with the range file it was loaded with (the
tooltip of an entry shows both paths). An entry opens its file with that range file, or asks for one
if the range file no longer exists. Whether a file still exists is checked in the background, so
an unreachable network drive does not freeze the window: a file that is missing or unreachable is
grayed out as "(missing)", and **Remove missing entries** at the end of the menu takes such entries
out. Chosen while that check still runs, an entry only says "Still checking whether <name> is
reachable -- try again in a moment."

**Remove dataset.** A right click on a dataset in the list offers **Remove dataset**: it stops the
dataset's computations (waiting for one that is running), removes its tabs and frees its memory.

**Files on a network drive.** LIME does not read an `.epos` file into memory as a whole: it reads
the part a computation needs, when it needs it, directly from the file. On a network drive every one
of these reads goes over the network, which is slower, and a connection lost in the middle of a
read can end LIME without a message (the next start then says so, [Log file](#getting-started-log)).
Copy a dataset to a local drive before loading it where you can. The log notes for every dataset
whether it lies on a network drive.

<a id="getting-started-window"></a>

### 1.3 The main window

<img src="user_guide/img/getting_started_window_light.png" width="1100" alt="The main window of LIME with a synthetic dataset loaded: the dataset list and the species selection on the left, the tabs of the dataset in three groups at the top, the Multiplicity tab below them.">

*The main window with one dataset loaded.*

LIME follows the light or dark mode of Windows for its windows, controls and plots, also when the
mode is switched while LIME runs. **View → Light plot background** overrides the plots' background
until the mode of Windows changes the next time; an export chooses its background in the export
dialog. The same window in dark mode with a dark plot background:

<img src="user_guide/img/getting_started_window_dark.png" width="1100" alt="The same main window in dark mode, with a dark plot background.">

The pictures in the rest of this guide are taken in light mode.

**The left column** holds, from the top:

- **Meta analysis**, the entry above the datasets: the page that compares several measurements of a
  series in one place ([Meta analysis](#meta-analysis)). It loads its own files, independent of the
  datasets below.
- **The dataset list:** one row per loaded dataset, its file name with its numbers of ions, events
  and species. A click shows the dataset's tabs on the right; a name cut off by a narrow column shows
  in full as a tooltip. A right click offers **Remove dataset** ([Loading data](#getting-started-loading)).
- **Species selection:** one check box per species of the selected dataset's range file, in the
  species' color of the mass spectrum. Unticking a species takes it out of every tab that uses
  species (the ranges of the mass spectrum, multiplicity, composition, co-evaporation, succession,
  Saxey, interface): its ions count as unranged there, as if its ranges were not in the range file.
  The file itself is not changed; the choice is kept per dataset, and ticking the species again
  brings it back. **Select all** and **Remove all** above the list tick or untick every species at
  once, as one change of the selection; a button with nothing to do is gray. Without a range file
  both are gray, and the list says "No range file loaded. There is nothing to select species
  from."

**The tabs** of the selected dataset stand in three groups, set apart by a gap and a thin line: the
spectrum and the events (Mass spectrum, Composition, Multiplicity, Pulse statistics, Dead time), the
correlations (Saxey, Correlations, Pair correlation, Co-evaporation, Succession) and the spatial
tabs (Field, Interface, 3D volume). Every tab has an icon above its name; in a narrow window the
names get smaller, and where they no longer fit only the icons are shown. The tooltip of a tab
gives its full name and what it shows. Most tabs compute when they are first shown, not when the
dataset is loaded, and keep their results per dataset and settings, so going back to a tab costs
nothing.

**The status bar** at the bottom shows what LIME is doing: loading, a failure, a hint. While any
computation runs, in any dataset, a spinning circle turns at its right end. The Saxey and the Pair
correlation tabs stay usable while they compute: a setting can be changed before the result of the
last one arrives. Until the image shown belongs to the settings shown, the status bar says so in an
orange notice, "Computing… showing previous result", with **Cancel**: it stops the running
computation, keeps nothing of it and leaves the result shown in place.

LIME remembers the size and position of the window and the widths of its columns and panes for the
next start.

<a id="getting-started-plots"></a>

### 1.4 Working with plots

The 2D plots of every tab are handled the same way; each tab's "How to use it" says what differs.

- **Zoom in:** drag a rectangle with the left mouse button. Dragging below the x-axis or beside the
  y-axis zooms that axis alone.
- **Zoom with the wheel:** Ctrl + mouse wheel zooms in and out about the mouse. The wheel alone
  scrolls the tab, so a plot is never zoomed by accident on the way down.
- **Move:** drag with the right mouse button.
- **Show everything again:** a double click in the plot, or **Reset zoom** where a tab has it. A
  double click on an axis resets only that axis.
- **The 3D views** (Interface, 3D volume): drag with the left mouse button to rotate, with the right
  button (or the middle one) to move the image, and the mouse wheel zooms. **Reset view** brings the
  camera back to its first framing of the dataset.

**Color bars.** A map (Saxey, Correlations, Dead time, Co-evaporation, Succession, Field) has a color
bar beside it. The bar shows the colors between its two bounds; each handle sits at a bound.

- Drag a handle to move its bound to the value under the mouse.
- Click on the bar to set the nearer bound to the value clicked.
- A double click on the bar, or **Reset color range to auto** in its right-click menu, sets both
  bounds back to *auto*: the 0.5 % and 99.5 % points of the data, not its extremes.
- The fields beside the bar (**Color min** and **max**, or **Color ±** for a scale symmetric about
  its center) take the bounds as numbers; a field says *auto* while its bound follows the data.

**The right-click menu of a plot** has:
- pyqtgraph's entries for the view (view all, the two axes, the mouse mode);
- **Plot Options** with **Grid**, the grid lines of the axes. The other options of pyqtgraph's
  menu are left out: they do not work with what LIME draws (error bars in log coordinates,
  markers, bars, step histograms, the log check boxes of the tabs);
- **Export plot…** and **Export data…** ([Exporting plots and data](#getting-started-export)).

The Pair correlation plot also has **Reset y-axis range to auto** there: it sets the **y-axis**
fields of the tab back to *auto*.

<a id="getting-started-export"></a>

### 1.5 Exporting plots and data

Every plot is exported on its own, as it is shown: the current zoom, color scale and settings of
its tab. The small button in the plot's top right corner, or a right click on the plot, offers:

- **Export plot…** opens the export dialog, settings on the left and a preview of the exported
  picture on the right, which follows every change:
  - **Format:** PNG (an image), SVG or PDF (vector graphics: axes, lines and text stay sharp at any
    size; a map is embedded as an image without loss). A 3D view is an image in every format, so it
    has no SVG.
  - **Width** and **Height** of the whole figure in millimeters (120 × 90 mm at first), axes,
    labels and color bar included; a square plot (Saxey, the field map, the matrices) is fitted
    into the frame, which is square by default.
  - **Resolution** in dpi (300 at first; only for PNG), **Line width** and **Font size** in points
    (1 pt and 9 pt), and the **Font** (Calibri, or Carlito, which has Calibri's letter widths, where
    Calibri is not installed).
  - **Style:** *Light background* (the default, whatever the program shows) or *As on screen*.
  - **Legend:** with or without the plot's legend (ticked at first). Grayed out for a plot without
    one. A legend inside the plot area stays whole inside it and covers no data at the size of the
    export: where it would cover a curve or reach past the area in its corner, it moves to a free
    corner, if need be with its text at 85 % or 70 % of the font size (at least 6 pt); where no
    corner is free, the dialog says so under the preview, and a larger figure, a smaller font or
    the legend left out helps. The Multiplicity and Meta analysis tabs place their legends by
    rules of their own (described there).
  - **Write metadata file:** beside the picture a text file of the same name (`<name>.txt`) with
    the parameters the plot was made from (dataset, range file, the tab's settings, the axis
    ranges). Off at first: the picture file holds the same text itself, in every format
    ([What is recorded](#export-recorded) says where and how to read it), so the file beside it
    is only a copy for those who want one.

  The dialog remembers its settings for the next export, "Write metadata file" included.
- **Export data…** writes the numbers the plot shows as a CSV file: *CSV* with a decimal point, or
  *CSV for Excel (German locale)* with a decimal comma and semicolons, each with the same
  parameters in comment lines at the top. A 3D view has no data export.

<img src="user_guide/img/getting_started_export_dialog_light.png" width="932" alt="The export dialog of the mass spectrum: on the left format PNG, width 120 mm, height 90 mm, resolution 300 dpi, line width 1 pt, font Calibri, font size 9 pt, style Light background, the check box Legend (grayed out, the spectrum has none) and the check box Write metadata file (not ticked); on the right the preview of the exported spectrum.">

*The export dialog of the mass spectrum at its first settings.*

While a tab computes, or still shows its previous result next to settings already changed, its
plot is not exported: the parameters would not describe the picture. Sizes, fonts, what the
parameters hold and the columns of each data export are in [Export in detail](#export); which names
stay the same from version to version, for scripts that read the exports, in
[Stability of the export formats](#export-stability).

<a id="getting-started-copy-tables"></a>

**Copying tables.** Every table of the program (the composition, the decay channels, the
co-evaporation table, the multiplicity counts, ...) copies its cells as text: **Ctrl+C** the
selected cells, a right click **Copy** or **Copy whole table**, with the column headers as the first
line and a tab between the cells, as shown on screen with a decimal point and without thousands
separators. **Copy for Excel (German)** in the same menu copies like **Copy** with a decimal comma
in the numbers, as the data export "CSV for Excel (German locale)" writes them: Excel set to German
then reads them as numbers ("12.34 % ± 0.05 %" becomes "12,34 % ± 0,05 %", which stays text there
because of its "%" and "±"). **Ctrl+A** selects the whole table where several rows can be selected; in a table where
a click selects one row to highlight something (a decay track, a range) use **Copy whole table**.
With nothing selected, Copy takes the whole table. Only the rows and columns shown are copied, in
the order shown.

<a id="getting-started-remembered"></a>

### 1.6 Remembered settings

Every view remembers the analysis settings last used in it and restores them
the next time it opens — after a restart, and for every dataset loaded. Each
view with settings has a "Reset to defaults" button: it sets that view's
settings back to the defaults in the code and forgets what is stored for it;
other views keep theirs. A reset computes once, with all defaults in place, not
once per setting. Remembering only saves retyping; reproducibility is
the export's job ([What is recorded](#export-recorded)), which records the settings a plot was made
with whatever is remembered.

**What is remembered** is the method: bin widths, voxel size, minimum
occupancy, smoothing, thresholds, color scales, event selection and
tolerances — values that make sense for another dataset as well. **Not
remembered** is whatever depends on the dataset, decided by the question
whether the value means the same thing in another dataset:

| View | Remembered | Not remembered |
|---|---|---|
| Mass spectrum | x-axis (m/n or ToF), bin width (each axis its own), logarithmic y-axis | zoom |
| Multiplicity statistics | variant, efficiency correction on/off, window of "Events split across pulses", "Estimate PME without in-flight dissociation" | detection efficiency ε and its uncertainty (a property of the dataset and its instrument), n_max (at least the dataset's largest multiplicity), "Reliable up to m" (instrument), "Histogram for m before" (its items come from the dataset), FWHM/m of the estimate (dataset) |
| Co-evaporation | multiplicity, matrix value | color range |
| Succession | quantity, show, direction difference, min. single events, permutations, all events | held cell, color range |
| Field | tolerance, events, exclude events with several ions, background on/off, sideband widths and gaps, map bin, map sections, course sections, show, map colors (once chosen), map view and θ, pixel size | ticked pairs and their isotopes, pair shown, section shown, color range |
| Saxey correlation | mode, color scale (once chosen), bin width, "Show decay tracks" | mass range (depends on the material), "Show ranges" (range file), the "Show" marks of the channels in "Decay channels" (range file), zoom, color range |
| Interface analysis | mode, field, proxigram quantities, voxel size, minimum occupancy, smoothing and sigma (each mode its own), threshold, features above or below it, margin to surface, minimum feature size, leave out ions at cut edges, one curve per feature, show PME volume, opacity, color scale, fix range to 0–1, interpolation, show axes, proxigram bin width, max distance, min ions/bin | target species, region and its bounds, fitted plane, selected features, camera |
| Correlations | mode, x and y quantity, bins, min ions/bin | zoom, color range |
| 3D volume (PME, PMI) | quantity (PME or PMI), voxel size, minimum occupancy, profile axis (3D and 2D each), opacity, color scale, fix range to 0–1 (PME and PMI each; PMI automatic by default), interpolation, show axes, display (3D/2D), view and θ | ions (all ions, a species, unranged: every dataset starts with all ions), camera, color range |
| Dead-time histogram | multiplicity range, max ToF difference, bins | zoom, color range |
| Pair correlation g(r) | mode, window (event mixing), max. pulse gap (successive singles), multiplicity range, bin width, logarithmic y-axis | y-axis range, zoom |

Pulse statistics and Composition have no settings to remember. A color scale
that follows the theme is remembered only once it has been chosen. A
multiplicity (range) is restored once the dataset has set its bounds; if it
lies beyond this dataset's largest multiplicity, the view uses its default,
and the remembered value stays for the next dataset. Where a dataset rules a
remembered choice out — a ranged variant or concentration without a range
file — the view shows the fallback and keeps the remembered choice.

The values are stored with every change, not on closing, in the application's
QSettings (`view_settings/v1/<view>/<setting>`, JSON-encoded). A stored value
that is unreadable, of the wrong type, outside the control's range or no longer
a setting falls back to the default with a warning in the log; settings of
another schema version are ignored, also with a warning. The log is a file in
LIME's data folder (on Windows `%LOCALAPPDATA%\lime-apt\lime-apt\logs`, up to
5 MB per file, four older files kept), which also records unhandled errors;
"Help → Open log folder" opens it. Old settings can never
keep the program from starting.

<a id="getting-started-settings-groups"></a>

### 1.7 Settings groups

The Field, Interface and 3D volume tabs have many settings, most of them rarely changed. They keep
the settings changed most often in one row and put the others into groups, closed at first.

<img src="user_guide/img/getting_started_settings_groups_light.png" width="906" alt="The settings of the Field tab: the row of the main settings, below it the headers of the groups Charge states, Background and Map and course with their summaries, the header of Background with its value on in bold green, and the Background group opened in a card below the headers with its check box and the widths and gaps of the sidebands.">

*The settings of the Field tab with the group Background opened and switched on.*

- **The header** of a group, in a strip below the main row, shows an arrow, the group's title and a
  short summary of its current values. A click on the header, or Space or Enter while it has the
  keyboard focus, opens the group: its controls appear in a card below the strip. A closed group's
  controls are only hidden; their values still apply.
- **Changed values stand out.** A value that differs from its default and acts in the present state
  is shown bold in green (in a Windows contrast theme in the text color); a value that differs but
  has no effect now (a setting of a part that is switched off) is shown muted. A summary too long
  for its header leaves out unchanged values first, so a changed one is never the one hidden; its
  tooltip has the whole summary.
- **Open or closed** is remembered per group and tab. **Reset to defaults** sets the settings of the
  tab back to their defaults ([Remembered settings](#getting-started-remembered)) and leaves the
  groups open or closed as they are.

<a id="getting-started-explanations"></a>

### 1.8 Explanations, tooltips and this guide

Every tab starts with an **explanation card**: one line saying what the tab computes, and a chevron
that opens the details. The details end with the line **Computed in: …; reference: …**, the
functions that compute what the tab shows and the plain reference implementation of the same
computation (`lime_apt.reference`), and with the link **User guide: <chapter>**, which opens the
chapter of this guide on that tab. Opening or closing one card opens or closes the cards of every
tab.

This guide opens in your web browser and needs no internet connection: it is a single page shipped
with the program.

- **Help → User guide** opens it at the beginning.
- **F1** opens the chapter of the tab you are looking at (on the meta analysis page, its chapter;
  with no dataset loaded, the beginning).
- The link at the end of an explanation card opens that tab's chapter.

**Tooltips.** Rest the mouse on a control, a column header, a tab, a plot or a cell of a table for a
short explanation; most settings say there what they do and what their range is, and a value cut
off in a narrow cell shows in full. A tooltip stays for 10 s, a long one 40 ms longer for every
character beyond the hundredth, and goes when the mouse leaves what it belongs to. The tooltips of
menu entries are shown by Qt itself and stay 10 s.

**The line "Computed in".** The details of an explanation card end with a line such as
"Computed in: lime_apt.analysis.multiplicity.multiplicity_statistics, …; reference:
lime_apt.reference.multiplicity". The first part names the functions of the program's library that
compute what the tab shows; the second the module of `lime_apt.reference`, a second implementation
of the same computation, written plainly to be read and checked rather than to be fast. The tests
compare the two on synthetic data ([Validation](#validation)). Both names point into the source
code of the program, for a reader who wants to see how a number came about or cite it in a methods
section.

<a id="getting-started-log"></a>

### 1.9 Log file, About and reporting a problem

LIME keeps a log file in its data folder ("Help → Open log folder"; up to
5 MB per file, four older files kept). Each session starts with LIME's
version and commit, the versions of Python and the libraries, the system, the
memory (RAM, commit limit, page file; on Linux, which normally overcommits
memory, the available memory instead of the commit limit) and the screens. After that, one line
records each thing you did and each computation LIME ran: a dataset loaded or
removed (with its size, whether it is on a network drive and how many datasets
are loaded), a tab shown, a dialog, an export, a computation started and ended
(with its main settings, its duration and whether it finished, failed or was
canceled). Memory use is written on every load and when it changes. The log
also records warnings and errors, including those from Qt, Python's own
warnings (e.g. from numpy) and errors in background threads. It names the files you loaded but contains no data.

If LIME closes unexpectedly, for example after a crash in a graphics driver or
a read error on a network drive, the next start says so in the status bar,
with the last step before it closed. Move the mouse over the status bar to see
the last 30 steps. The details are in `crash-last.log` in the log folder.
If LIME fails before its window library could be loaded, it still writes the error to the log file;
that run's first line names LIME's version and commit ("LIME <version>, commit <commit>: start
without Qt").

**Reporting a problem.** "Help → Save diagnostic report…" saves a ZIP file to attach to the bug
report. It holds:

- `system.txt`: the versions of LIME (and its commit), Python, Qt and the libraries; the operating
  system and its version, the number of processors, the memory (RAM, page file, what is in use
  now); the screens with their resolution and scaling; the Qt platform and theme; and the last
  steps of the current session: tabs shown, dialogs opened, the names of the datasets loaded
  (with their numbers of ions and events, and whether they lie on a network drive), the
  computations with their settings, and the names of exported files.
- the log files (`lime-apt.log` and its older copies) with the same kind of lines from earlier
  sessions, plus warnings and errors with their details. These contain **local file paths**: the
  path of the log folder itself (which, on Windows, includes the user name), the paths of files
  that failed to load or export, and the paths in the details of an error; under Linux the line
  of a dataset on a network drive names the server and share it is mounted from.
- the crash logs (`crash-last.log` and the like) of runs that ended unexpectedly, with the same
  kind of steps.

It contains no data files, range files or analysis results (no ion positions or masses; of a
dataset only the counts named above). The ZIP can be opened and its text files read before sending
it; a path or file name that should not be passed on can be replaced in them.

**Help → About LIME** shows the version of LIME and the git commit it was built from ("+dirty" when
the source had changes not committed), the versions of Python, Qt, PySide6, pyqtgraph and NumPy,
the path of the log file and the license. **Copy to clipboard** copies all of it as plain text, one
"name: value" line each, for a bug report. The dialog does not block the window and can stay open.

<a id="mass-spectrum"></a>

## 2. Mass spectrum

<a id="mass-spectrum-what"></a>

### What it shows

The number of ions per bin of the **mass-to-charge ratio** m/n (in Da), or, on request, of the raw
**time of flight** (in ns). Every ion of the dataset is counted, whatever the size of its event and
whether or not it lies in a range. The tab shows

- the spectrum as a filled step curve, with the **ranges** of the range file colored into the peaks,
  each in the color of its species,
- beside it the **range table**: every range with its species, its lower and upper end and the
  number of atoms of its species.

Nothing is fitted or subtracted: no background, no deconvolution of overlapping peaks. The colored
areas are the ranges as the file defines them.

<img src="user_guide/img/mass_spectrum_overview_light.png" width="922" alt="The Mass spectrum tab: the x-axis, bin width and logarithmic y-axis controls at the top, the spectrum of a synthetic dataset with four peaks colored by their ranges, and the range table on the right.">

*The Mass spectrum tab at its defaults, on the synthetic dataset.*

<a id="mass-spectrum-how"></a>

### How to use it

1. Load a dataset; for the colored ranges and the range table, load its range file with it
   ([Loading data](#getting-started-loading)). Without a range file the tab shows the spectrum
   alone and says "No range file loaded" beside it.
2. Open the tab **Mass spectrum**. It computes at once, also before the tab is shown.
3. Find a peak: **drag a rectangle** over it to zoom in, or **click a row of the range table** to
   zoom to that range (with a margin of a tenth of its width, at least 0.05 Da on each side).
   Drag below the x-axis or beside the y-axis to zoom that axis alone; a double click on an axis
   resets that axis, a double click in the plot (or **Reset zoom**) the whole view. The right
   mouse button drags the view, Ctrl + mouse wheel zooms.
4. Switch on **Logarithmic y-axis** to see the background, small peaks and the tails of large ones
   next to the large peaks.
5. Change the **Bin width** for finer or coarser bins. With bins much wider than a peak, a colored
   area reaches up to a bin beyond its range on each side; the range table has the exact ends.
6. Choose **x-axis: ToF (ns)** to see the same ions over the raw time of flight
   ([Reading the result](#mass-spectrum-reading)).
7. Deselect a species in the **Species selection** list to take its ranges out of the colored areas
   and the table, as if they were not in the file; the curve stays the same.

<a id="mass-spectrum-settings"></a>

### Settings

"Remembered" means the program restores the value the next time the tab opens, for every dataset
([Remembered settings](#getting-started-remembered)); **Reset to defaults** sets every remembered
setting of this tab back to its default. Number fields take a point as the decimal separator,
whatever the language of Windows.

| Setting | Default | Remembered | What it does |
|---|---|---|---|
| **x-axis** | m/n (Da) | yes | What the x-axis shows: the mass-to-charge ratio, or the raw time of flight of the `.epos` file. Each has its own bin width; only the one of the axis shown is visible. Over the time of flight the ranges and the range table are left out. |
| **Bin width (Da)** | 0.1 Da | yes | Width of a bin of the mass-to-charge ratio. Range 0.001 to 50 Da. The bins run from the smallest to the largest m/n in the file. |
| **Bin width (ns)** | 0.5 ns | yes | Width of a bin of the time of flight, shown in place of the other with **x-axis: ToF (ns)**. Range 0.001 to 1000 ns. |
| **Logarithmic y-axis** | off | yes | Counts on a logarithmic axis. A bin with no ion is not drawn there (the axis starts at 1). |
| **Reset zoom** | – | – | Shows the whole spectrum again (or double-click the plot). The zoom is not remembered. |

The x-axis and the bin widths are grayed out while the spectrum is computed. Neither axis can be
moved below 0.

<a id="mass-spectrum-reading"></a>

### Reading the result

- **Peaks.** A colored area is the counts of the bins that overlap a range; its color is that of the
  species in the range file. The gray curve under the colored areas is every ion, so gray between
  the colored areas is what no range covers: background, unranged peaks, the tails of peaks
  beyond their ranges.
- **The logarithmic axis** shows how much lies outside the ranges. A flat level between the peaks
  is the background; a raised level between two peaks can be fragments of molecular ions that
  split in flight, which arrive between the mass-to-charge ratio of the fragment and that of the
  parent ([In-flight dissociation](#saxey-dissociation)).

<img src="user_guide/img/mass_spectrum_log_light.png" width="922" alt="The same spectrum with a logarithmic y-axis: a flat background of about a hundred counts per bin from 20 to 120 Da, raised between the Co and the Nb peak, and the four colored peaks reaching above ten thousand.">

*The same spectrum on a logarithmic y-axis. The synthetic dataset has a flat background and decays
of CoNb²⁺ into Co⁺ and Nb⁺, whose fragments raise the level between the Co and the Nb peak.*

- **A range too narrow or too wide.** Zoom to a peak (a click in the range table) and compare the
  colored area with the peak: a range that cuts a flank leaves part of the peak gray, which every
  tab that uses the range file counts as unranged; a range that reaches far into the background
  counts background as that species.
- **Overlapping ranges.** The range table lists the ranges sorted by their lower end, so an overlap
  shows as a lower end below the upper end of the row before. An ion in the ranges of two species
  is *ambiguous*: the other tabs leave it out or count it apart
  ([Species of an ion](#mass-spectrum-species)).
- **Time of flight.** The time of flight is the raw value of the file: not corrected for the voltage
  or the flight path, as the mass-to-charge ratio is. Its peaks are therefore wider than in the m/n
  spectrum (the voltage changes during the measurement, and the same mass arrives at a different
  time depending on when it evaporated), and peaks of equal width in Da are not of equal width in
  ns. Use it to check the raw data, e.g. for a peak that is narrow in time but smeared in m/n, or
  the other way round. The ranges are ranges of m/n and are not drawn over the time of flight.

<img src="user_guide/img/mass_spectrum_tof_light.png" width="922" alt="The Mass spectrum tab with x-axis ToF: four gray peaks between 350 and 700 ns, each with a tail towards later times, no colored ranges, and in place of the range table the note that the ranges are ranges of m/n.">

*The synthetic dataset over the raw time of flight, bin width 0.5 ns. Its flight times carry a delay
of a few nanoseconds, the tail of each peak towards later times. No range is drawn; the range table
gives way to a note.*

<a id="mass-spectrum-method"></a>

### Method details

<a id="mass-spectrum-bins"></a>

#### The bins

The spectrum is a histogram of every ion's mass-to-charge ratio (`lime_apt.analysis.spectrum.mass_spectrum`).
The bins run from the smallest to the largest value in the file: their number is the span divided
by **Bin width**, rounded to a whole number, and the edges are spaced evenly between the two ends,
so a bin can be a little wider or narrower than the width set (by at most half a bin over the
whole span). The last bin includes its upper edge, so the largest value is counted. The time of
flight is binned the same way, from its own smallest to its largest value.

A range is colored into every bin it overlaps, with that bin's full count, so with bins wider than
a peak the colored area reaches up to a bin beyond the range on either side. The counts of a
colored area are therefore not the number of ions in the range; that number, and everything the
other tabs compute, comes from the species of each ion below, not from the bins.

<a id="mass-spectrum-species"></a>

#### Species of an ion

The range file assigns a species to every ion by its
mass-to-charge ratio $m$. A range is half-open, $[\text{lower}, \text{upper})$:
an ion is in it when $\text{lower} \le m < \text{upper}$. Where two ranges
touch, the shared boundary therefore belongs to the upper one, whether or not
the file has overlapping ranges elsewhere, and the upper end of a range with
no range adjoining is in no range. A closed upper end would put a mass on a
shared boundary into both ranges, so that it would be ambiguous as soon as the
file had a genuine overlap anywhere. The difference matters only
for a mass exactly on a range end; the masses are `float32`, so that needs a range end
that is a number a `float32` can hold exactly, which range files written with a
few decimals rarely contain.

Ranges whose species have the same composition (e.g. two charge states, or two ranges of one
peak) are one species. An ion in the ranges of several species is *ambiguous*: it has no species,
like an unranged ion, but is counted apart from the unranged ones; the tabs leave it out of their
fractions, and a tab that treats it otherwise says so ([Range files](#file-formats-rrng)). A species deselected in the **Species
selection** list is treated as if its ranges were not in the file: its ions become unranged in
every tab.

<a id="mass-spectrum-export"></a>

### Export

- **Export plot…** (the button in the plot's top right corner, or right click on the plot): the
  spectrum as PNG, SVG or PDF ([Exporting plots](#getting-started-export)). The file records the
  x-axis, the bin width, whether the y-axis is logarithmic, that every ion is counted, and whether
  the ranges are colored in.
- **Export data…** (same menus): the spectrum as CSV, one row per bin (`x_low`, `x_high`, `y`), the
  counts as counted, not their logarithm. In the m/n view each colored range is a series of its own
  (`series` "range <species>", the counts of the bins it overlaps), beside the series "all ions".
- The range table has no export of its own (the range file is the source); **Copy whole table** in
  its right-click menu copies it as text ([Copying tables](#getting-started-copy-tables)).

<a id="composition"></a>

## 3. Composition

<a id="composition-what"></a>

### What it shows

What the ranged ions of the dataset consist of, counted from the range file. The tab shows

- the **PMI** (probability of molecular ions): the fraction of ranged ions whose species has more
  than one atom, with its error and the two counts it is made of,
- the **mean fragment size**: the mean number of atoms per ranged ion,
- a line with the number and share of **unranged** ions (in no range) and of **overlapping-range**
  ions (in the ranges of more than one species),
- the **element table**: every element with its number of atoms and its share of all atoms, with
  its error,
- the **species table**: every species of the range file with its number of atoms, its number of
  ions and its share of the ranged ions.

<img src="user_guide/img/composition_light.png" width="922" alt="The Composition tab: PMI and mean fragment size in a highlighted box at the top, the line with the unranged and overlapping-range ions, the element table with Co, Nb and Al, and the species table with Co, Nb, Al and CoNb.">

*The Composition tab on the synthetic dataset: one molecular species, CoNb, which contributes one Co
and one Nb atom to the element table.*

<a id="composition-how"></a>

### How to use it

1. Load a dataset with its range file ([Loading data](#getting-started-loading)). Without a range
   file the tab says so and shows nothing else: every number here needs the species of the ions.
2. Open the tab **Composition**. It computes when it is shown for the first time.
3. Read the PMI and the mean fragment size at the top, the element shares and the species below.
4. To leave a species out, deselect it in the **Species selection** list: its ions then count as
   unranged, as if its ranges were not in the file, and every number is computed again.

<a id="composition-settings"></a>

### Settings

The tab has no settings of its own. What it counts depends on the range file and on the **Species
selection** list only; there is nothing to remember and no **Reset to defaults**.

<a id="composition-reading"></a>

### Reading the result

- **The denominator is the ranged ions.** PMI, mean fragment size and the species shares are
  fractions of the ions in a range of exactly one species; unranged and overlapping-range ions are
  in neither numerator nor denominator. Their share (of all ions) is in the line below the box: a
  large share of unranged ions means the composition describes only part of the specimen, and a
  range that cuts a peak's flank moves ions out of it ([What actually dominates](#statistics-range-boundaries)).
- **The PMI depends on the range file.** A species counts as molecular when its composition in the
  range file has more than one atom, whatever its charge. A peak ranged as a molecular ion in one
  range file and left out of another changes the PMI; compare PMI values only with the same
  ranging ([PMI, the share of molecular ions](#composition-pmi)).
- **Atoms, not ions.** The element table counts atoms: a molecular ion contributes each of its
  atoms. The element shares are therefore not the ion shares of the species table, and they are
  what a composition of the specimen means.
- **The errors** are statistical, taken over events: the ions of one event, and the atoms of one
  molecular ion, are not independent ([Errors](#composition-errors)). They do not contain the
  uncertainty of the ranging, which is usually far larger.
- **Detection efficiency.** Ions the detector misses are missing from every count here; the
  shares are not corrected for it, and a species detected less efficiently than another is
  underrepresented.

<a id="composition-method"></a>

### Method details

<a id="composition-pmi"></a>

#### PMI, the share of molecular ions

The probability of molecular ions (PMI) is the share of ions whose species
consists of more than one atom. The denominator is **only the ranged
ions**: unranged and ambiguous ions enter neither numerator nor
denominator and are reported separately.

This choice is not self-evident and changes the result considerably: relating
to all ions instead lowers the PMI by about the share of unranged ions, which
in a measurement with many unranged ions is many percentage points.

Whether a species is molecular is read from its composition in the range file
(`Element:Count` entries of its ranges): more than one atom in total. The charge
does not enter, and neither does whether the ion actually reached the detector
whole: a molecular ion that split in flight arrives as two fragments, outside
the ranges or in those of the fragments, and is missing from the numerator
([In-flight dissociation](#saxey-dissociation)).

<a id="composition-fragment-size"></a>

#### Mean fragment size

The mean number of atoms per ranged ion: the sum over the ranged ions of the
number of atoms of each ion's species, divided by the number of ranged ions.
An ion of a single atom counts 1, a CoNb ion 2. It is 1 exactly when there is
no molecular ion; unlike the PMI, it also tells large molecular ions from
small ones.

<a id="composition-elements"></a>

#### Element shares

Each ranged ion contributes the atoms of its species' composition to their
elements: a CoNb ion adds one Co and one Nb atom. The share of an element is
its number of atoms over the number of atoms of all elements. Unranged and
overlapping-range ions contribute nothing; their elements are unknown. The
result is the composition of the ranged part of the specimen, without any
correction for ions missed by the detector, for peaks overlapping in the
spectrum, or for molecular ions that split in flight.

<a id="composition-errors"></a>

#### Errors

All errors of the tab are statistical errors over events, from the same ratio
estimator as every local fraction ([Local fractions and composition](#statistics-local)):
each event contributes the sums of its ranged ions (PMI: molecular ions over
ranged ions; fragment size: atoms over ranged ions; element share: atoms of the
element over all atoms). This accounts for the correlation between the ions of
one event and for the atoms of one molecular ion arriving together. The error of
an element share can therefore be smaller than the binomial one: where elements
occur together in fixed ratios, in molecular ions or in events, their shares
vary less than independent atoms would ([Why the binomial formula is not sufficient](#statistics-events)).

<a id="composition-export"></a>

### Export

The tab has no plot, so there is no **Export plot…** or **Export data…**. The tables are copied
instead:

- **Ctrl+C** copies the selected cells, **Ctrl+A** first selects the whole table; a right click
  offers **Copy**, **Copy for Excel (German)** and **Copy whole table**. With nothing selected, Copy
  takes the whole table too.
- The text is one line per row, the cells separated by tabs, the column headers as the first line,
  so it can be pasted straight into Excel, Origin or a text editor. The cells are copied as shown:
  numbers with a decimal point (whatever the language of Windows), "%" and "±" where the cell shows
  them, no thousands separators. Excel set to German takes a decimal point for a date or text: use
  **Copy for Excel (German)**, which writes a decimal comma.
- Several selected cells give the rectangle of their rows and columns; a cell inside it that is not
  selected stays empty.

Every table of the program copies the same way ([Copying tables](#getting-started-copy-tables)).
The [meta analysis](#meta-analysis) collects PMI, mean fragment size and atom fractions of several
measurements and plots them against each other or against what was entered for each.

<a id="multiplicity"></a>

## 4. Multiplicity

<a id="multiplicity-what"></a>

### What it shows

How many ions each evaporation event produced, and what that means for the **PME**, the
probability of multiple events: the fraction of ions that arrived together with at least one other
ion in the same pulse. The tab shows

- a bar chart of the **ion count per multiplicity** (how many ions belong to events of 1, 2, 3, …
  ions),
- a table with the ion and event counts per multiplicity, their fractions and their errors,
- the **PME** as a large number at the top right, and, on request, the PME **corrected for the
  detection efficiency** and an estimate of the PME **without in-flight dissociation**,
- below the chart, the collapsible section **Events split across pulses**: a diagnosis of whether
  the acquisition wrote large bursts as two events in consecutive pulses.

<img src="user_guide/img/multiplicity_overview_light.png" width="922" alt="The Multiplicity tab: the variant and correction settings at the top, the PME tile at the top right, the bar chart of the ion count per multiplicity and the table of counts.">

*The Multiplicity tab at its defaults, on a synthetic dataset (see [Screenshots](#appendix-screenshots)).*

<a id="multiplicity-how"></a>

### How to use it

1. Load a dataset (an `.epos` file, with its range file if you want the ranged variants; see
   [Loading data](#getting-started-loading)) and select it in the dataset list.
2. Open the tab **Multiplicity**. It computes when it is shown for the first time; the status bar
   shows a spinner while it runs. The chart, the table and the PME appear together.
3. Choose the **Variant**: which ions are counted and how the multiplicity of an event is
   determined. Start with *All ions*; it is the quantity that is comparable with published PME
   values.
4. To compare with a measurement from another instrument, tick **Correct for detection
   efficiency** and enter the **detection efficiency ε** of the instrument that recorded *this*
   dataset. The corrected counts appear as outlined bars next to the observed ones, and a second
   tile shows the corrected PME.
5. Optionally tick **Estimate PME without in-flight dissociation**. This is slow on large
   datasets; a **Cancel** button appears beside it while it runs.
6. To check whether large bursts were split across two pulses, open **Events split across
   pulses** below the chart. It is computed only while it is open.
7. Export the chart or its data with the button in the chart's top right corner, or with a right
   click on the chart ([Export](#multiplicity-export)).

Ctrl + mouse wheel zooms the chart, the mouse wheel alone scrolls the tab, and a double click resets
the view.

<a id="multiplicity-settings"></a>

### Settings

"Remembered" means the program restores the value the next time the tab opens, for every dataset
([Remembered settings](#getting-started-remembered)); **Reset to defaults** sets every remembered
setting of this tab back to its default. Values that belong to the dataset or its instrument are
deliberately not remembered.

| Setting | Default | Remembered | What it does |
|---|---|---|---|
| **Variant** | All ions (true multiplicity) | yes | Which ions are counted and which multiplicity each one gets; see the three variants below. The two ranged variants need a range file; without one the field is grayed out and *All ions* is used. |
| **Correct for detection efficiency** | off | yes | Computes the true multiplicity distribution and the corrected PME from the observed one ([method](#multiplicity-efficiency-correction)). Enables the four fields after it. |
| **ε** | 0.80 | no | Detection efficiency of the instrument that recorded this dataset: 0.80 for a LEAP 5000 XS, 0.55 for a LEAP 4000 X Si. It belongs to the dataset, not to the program: check which instrument recorded the data before you rely on the default. Range 0.01 to 1.00. |
| **±** | 0.02 | no | Uncertainty of ε. The correction is repeated at ε − u and ε + u; half the difference of the two PME values is the efficiency part of the corrected PME's error. |
| **n_max** | the largest observed multiplicity | no | The largest *true* multiplicity the correction considers; it cannot be set below the largest observed one. A true multiplicity above it is assumed not to occur. Too small a value cuts the corrected distribution at the top and makes the corrected PME too low. |
| **Reliable up to m** | 4 | no | Corrected counts above this multiplicity are drawn dashed and shown gray in parentheses in the table. Only the marking changes, not the numbers and not the corrected PME ([why](#multiplicity-conditioning)). |
| **Estimate PME without in-flight dissociation (slow)** | off | yes | Shows the tile with the PME after taking out the ions created by molecular ions that split in flight ([method](#multiplicity-dissociation)). Needs a range file and the variant *All ions*; in the ranged variants the tile is grayed out. |
| **FWHM/m** | auto | no | Relative peak width, the unit in which the dissociation estimate keeps clear of the peak lines and their crossings. *auto* (the lowest step of the field, or the **Auto** button) estimates it from the dataset: the median width of the single-isotope peaks of atomic ions. It is one value per dataset, shared with *Decay channels* in the Saxey tab: a change in either shows in the other. Range 0.1 to 50 × 10⁻³. |
| **Cancel / Compute** | – | – | Appears while the dissociation estimate runs (*Cancel*) and after a cancel (*Compute*, which starts it again). A count of the decay channels that finished is kept and shared with the Saxey tab. |
| **Window** (in *Events split across pulses*) | 50 ns | yes | Width of the time window after (and before) the last hit of an event in which the start of the following event is counted. Changing it computes the section again. Range 5 to 500 ns. |
| **Histogram for m before** (in *Events split across pulses*) | the first class | no | The multiplicity class of the event before whose time differences the histogram shows. Its entries come from the dataset. |

<a id="multiplicity-variants"></a>

**The three variants.** Take an event of eight ions of which three are ranged:

| Variant | The example event contributes |
|---|---|
| **All ions (true multiplicity)** | 8 ions of multiplicity 8 |
| **Ranged ions only (true multiplicity)** | 3 ions of multiplicity 8 |
| **Reranged (from ranged ions alone)** | 3 ions of multiplicity 3 |

- *All ions* is the basic quantity: how often the specimen emits several ions at once, whether or
  not they could be identified. Use it to compare with the literature.
- *Ranged ions only* restricts the ions, not the events: how are the identifiable ions distributed
  over the event sizes that actually occurred? Other programs show this variant when unranged ions
  are deselected, which is why different numbers can be reported from the same data.
- *Reranged* counts the multiplicity anew from the ranged ions. It approximates the
  **evaporation multiplicity** (the number of particles released rather than detector hits):
  dissociation products lie between the parent and the fragment mass, outside every range, and drop
  out. An event with exactly one ranged ion becomes a single event. **This variant is biased and
  not comparable with published PME values**: it also removes genuine background, it does not
  catch dissociation close to the tip (where the fragments reach their true mass), and the share of
  unranged ions rises with the multiplicity, so high multiplicities are cut more than low ones.

A species deselected in the **Species selection** list counts as unranged in both ranged variants,
as if its ranges were not in the file.

<a id="multiplicity-reading"></a>

### Reading the result

**The PME tile.** "value ± error", rounded to the error. The error is the statistical standard
error, taken over events, not ions ([why](#statistics-events)). It does not include the effect of
split bursts (below), which makes the PME slightly too low, by well under one percentage point.

**The chart.** Filled bars: observed ion counts per multiplicity, with error bars. With the
correction on, outlined bars next to them: the corrected ion counts (events before the
detection losses, times the multiplicity). A legend in the top right corner names every kind of bar and marker
the chart currently has. Where the plot area is narrower than the legend (a small window or export),
its long entries are wrapped over two or more lines, and a legend that would take more than 60 % of
the height is set tighter.

**The table.**

| Column | Meaning |
|---|---|
| Mult. | Multiplicity of the event. |
| Ions | Ions in events of this multiplicity, ± m × √(events): the ions of one event are not independent. |
| Ion frac. | Fraction of all counted ions. |
| Events | Events of this multiplicity, ± √(events). |
| Event frac. | Fraction of all events. Below 0.01 % it is shown with two significant digits, so a small share never reads "0.00 %". |
| Events (corr.) | With the correction on: events of this multiplicity before the detection losses, ± their statistical error. |

<img src="user_guide/img/multiplicity_correction_light.png" width="922" alt="The Multiplicity tab with the efficiency correction on: outlined bars of the corrected counts beside the observed ones, dashed above m = 4, the column Events (corr.) in the table, and the tile PME (corrected).">

*With the efficiency correction on (ε = 0.80 ± 0.02). The synthetic dataset was made by thinning a
known true distribution with ε = 0.80, so the corrected counts at m = 1 to 4 can be checked against
it.*

**How far to trust the corrected counts.**

- The error of a corrected count is the counting noise of the observed events carried through the
  correction. It does **not** contain the distortion by a step at the upper end of the observed
  distribution, which the correction amplifies over the three or four multiplicities below it, by
  far more than this error ([conditioning](#multiplicity-conditioning)). Counts above **Reliable up
  to m** are therefore dashed in the chart and gray in parentheses in the table.
- A **negative** corrected count is highlighted in the table and marked by a triangle on the
  chart's axis. Within a few errors of zero it is noise. Far below zero it says that the observed
  distribution does not fit the model of independent losses (a step or a limit at its upper end). A
  notice above the chart names such a count if it is more than 3 errors below zero, or at a
  multiplicity marked as reliable.
- The y axis is framed for the observed bars and the reliable corrected ones. A dashed bar that
  would reach beyond it is cut off at the top and marked by a triangle there; rest the mouse on it to
  see the value.
- The **corrected PME** is robust against all of this: a step at the upper end moves it by well
  under one percentage point, about as much as its error from ε.
- Neither error contains the bias from **detector dead time**: the correction assumes that every
  ion is lost independently, while the detector preferentially loses one of two hits that arrive
  close together. Read the corrected PME and the corrected high-multiplicity counts as **lower
  limits** ([dead time](#multiplicity-dead-time)).

**The tile "PME without in-flight dissociation".** The large number is the PME with the decays of
the decay channels rated *track-like* in the Saxey tab's *Decay channels* taken out, its ± marked
"stat." (statistical only); the line below it says "without the assigned decay channels". If the
channels have not been counted yet at this FWHM/m, the tile counts them itself, with the same
computation as *Decay channels*, and both tabs share the result. Without a decay channel in the
ranges, or with none rated track-like, nothing is taken out and the large number is the observed PME;
the line then says which. Below it:

- with the correction on, the corrected value;
- **whole sector excess taken out (upper estimate)**: the decays behind every excess pair of the
  sector taken out of the doubles and triples ([sector](#saxey-sector)). It takes out everything
  correlated that lies in the sector, decay or not, so it takes out more than the large number;
- a hint line, only where taking out the sector moves the PME by more than 3 statistical errors:
  "sector excess largely shared delays, not decays" when the pairs with both ions heavier than their
  peak (late together) are more than a third of the doubles' excess off the peaks, otherwise "sector
  may include correlated pairs that are not decays".

The tooltip of the tile lists, under **Further values**, the value with the sector's decays taken
out of events of every multiplicity ("incl. events of four or more ions, model-dependent"), the
decays per multiplicity, the multiplicities left out with the reason, and the share of the doubles'
excess that is "both heavier". **Neither value of the tile is a bound in either direction**: each
rests on assumptions of its own ([method](#multiplicity-dissociation)).

**The section "Events split across pulses".**

<img src="user_guide/img/multiplicity_split_events_light.png" width="922" alt="The section Events split across pulses opened below the chart: the window and class controls, the table per multiplicity class of the event before, the histogram of time differences with its shuffled control, and the share of late ions per multiplicity.">

*The section opened. The synthetic dataset contains no split bursts: the measured histogram
follows the shuffled control on both sides of 0, and the excess is within its error of zero.*

Per class of the multiplicity of the event before (1, 2–4, 5–7, 8, 9, ≥ 10):

| Column | Meaning |
|---|---|
| m before | Multiplicity class of the event before. |
| Events | Events of this class that have a following event in the file. |
| Next pulse (%) | Share of them whose following event is in the directly following pulse. |
| Pairs | Such pairs. |
| Entirely later (%) | Share of the pairs in which every hit of the following event is later than the last hit of the event before: measured / shuffled control / following events 2 to 10 pulses later. |
| Starts after (%) | Share that starts within the window after the last hit of the event before: measured / shuffled / 2 to 10 pulses later. |
| Starts before (%) | Share that starts within the window before it: measured / shuffled. Split bursts lower it. |
| Excess (%) | *Starts after*, measured minus shuffled, with its error over twenty parts of the measurement. |

The histogram (filled: measured; line: shuffled control) shows the time from the last hit of the
event before to the first hit of the following event; the curve on the right, the share of ions
with a flight time above the 90 % quantile of all ions, per multiplicity.

A split burst shows as **more pairs just after the end of the event before than the control has,
together with fewer pairs just before it**: in the histogram, a step at 0. The first parts of split
bursts also lack their late ions, so the curve on the right drops at the multiplicities where
bursts are split. An excess on *both* sides of 0 is something else: the same kind of ion has the
same flight time in two pulses, so small events that follow each other show it without any
splitting, and where a kind of ion follows itself less often than chance the excess is negative. A
positive excess alone is no proof. Where the signature is there, the excess is a **lower bound** of
the share of following events that are second parts of a split burst.

The section corrects nothing. The table, the PME and every other tab count the two parts of a
split burst as two events.

<a id="multiplicity-method"></a>

### Method details

<a id="multiplicity-comparability"></a>

#### Comparability between instruments

Every multiplicity figure depends on the detection efficiency ε. A LEAP 5000 XS reaches about
0.80, a LEAP 4000 X Si about 0.55. The observed multiplicity distribution is the true one,
binomially thinned: an event of eight released ions is registered on average as an event of seven
ions at ε = 0.80 and of four at ε = 0.55. Figures from different instruments are therefore not
comparable without back-calculation. The efficiency is a property of the dataset, not a global
setting, and every export that used it records the value.

Not to be confused with the detection efficiency is the **detection rate** (ions per pulse). The
operator sets it through voltage and pulse rate to hit a target evaporation rate; it is not a
property of the instrument.

<a id="multiplicity-efficiency-correction"></a>

#### Correction for the detection efficiency

`lime_apt.analysis.multiplicity.correct_multiplicity_for_efficiency`

**The response matrix** ([Köttgen et al. 2026](#ref-koettgen-2026)). If every ion of an event is lost independently with probability
$1-\varepsilon$, the number $k$ of observed ions of an event of true multiplicity $n$ is binomially
distributed. The probability of observing an event of true multiplicity $n$ as multiplicity $k$ is

$$R[k,n] = \binom{n}{k} \cdot \varepsilon^{k} \cdot (1-\varepsilon)^{n-k}, \qquad n \ge k.$$

$R$ maps the true onto the observed distribution: if `true` is the vector of event counts per true
multiplicity $n = 1 \ldots n_{\max}$, then $R \cdot \mathrm{true}$ is the expected observed event
count per multiplicity $k = 1 \ldots n_{\max}$. For $n \lt k$ the binomial coefficient is zero (an
event cannot yield more ions than it had), so $R$ is upper triangular.

**The correction solves this system for the true distribution**,
$\mathrm{true} = R^{-1} \cdot \mathrm{observed}$, instead of applying the losses forwards to the
already observed numbers. Thinning the observed distribution once more with $R$ "to account for the
losses" would be fundamentally wrong: **the observed multiple events are precisely those in which
nothing was lost** (or by chance little enough). They are not a random sample of all true events of
their multiplicity but the surviving subset; thinning them again counts the same selection twice.
Only the back-calculation, the inversion of $R$, goes in the right direction.

**The choice of $n_{\max}$** hardly matters as long as it is at least the largest observed
multiplicity: above that, the corrected PME changes only within floating-point accuracy, far less
than its error from ε. Below it the corrected distribution is cut at the top; the program therefore
does not allow a value below the largest observed multiplicity.

<a id="multiplicity-conditioning"></a>

**Conditioning: good for the PME, poor for the single counts.** The corrected PME depends on the
number of true single events and on the total number of ions. Both are sums in which the upper end
of the distribution carries little weight, and for the efficiencies above the PME is well
conditioned: a surplus of events at the upper end moves it by about half a percentage point.

The single corrected counts are a different matter. The condition number of $R$ with
$n_{\max} = 15$ is 270 at $\varepsilon = 0.80$ and $1.1 \cdot 10^{6}$ at $\varepsilon = 0.55$. The
rows of $R^{-1}$ alternate in sign, with coefficients that grow towards the upper end; at
$\varepsilon = 0.80$

$$\mathrm{true}(7) = 4.77\,N(7) - 9.54\,N(8) + 10.73\,N(9) - 8.94\,N(10) + \ldots$$

For a smooth observed distribution these terms nearly cancel. A step or a limit near its upper end
does not cancel: it is amplified, with alternating sign, over the three or four multiplicities below
it, and corrected counts can become negative. A dataset can have such a step, for example where the
acquisition splits large bursts ([Events split across pulses](#multiplicity-split-events)); the
default of **Reliable up to m** (4) keeps the corrected counts shown as reliable well below such an
upper end. Check the observed distribution for a step before reading corrected counts near its
upper end. Leaving the events above the step out does not help: cutting is itself a step and produces the same error on a smooth synthetic distribution.
A study of the upper end checked this on synthetic distributions thinned by the detection
efficiency: without a step the correction gives the true counts back exactly; with an excess put in
at $m = 8$ and 9 the corrected counts below it come out alternately too high and too low, as
described; and a correction that stops at the step makes the same error on a smooth distribution.
It was also checked on measured data (study not yet published).

**Error of each corrected count.** The observed counts $N(k)$ are independent with variance $N(k)$
(Poisson), and the corrected counts are linear in them, so their covariance is

$$\mathrm{Cov}(\mathrm{true}) = R^{-1} \cdot \mathrm{diag}(N) \cdot R^{-\mathsf{T}};$$

the square root of its diagonal is the error shown per multiplicity (`event_counts_err`). It is the
counting noise only. It grows quickly towards the upper end (at the top bin by the factor
$\varepsilon^{-n/2}$ over $\sqrt{\mathrm{true}}$), but it does **not** contain the distortion from a
step described above, which is systematic and can be far larger.

<a id="multiplicity-dead-time"></a>

**Caveat: dead time.** The model assumes independent losses per ion. The dead-time analysis
([Dead time](#dead-time-evidence)) refutes exactly that: ions of the same event arrive close together,
and the detector preferentially loses one of two hits arriving close together, a correlated loss
that is strongest at high multiplicity. The correction calculates back only the independent part of
the losses. The corrected PME is therefore a **lower bound** of the true effect of the finite
efficiency, as are the corrected counts at high multiplicity.

<a id="multiplicity-errors"></a>

#### Errors of the PME, the counts and the corrected PME

Why errors are taken over events and not over ions, and the two procedures that do it, are in the
appendix [Errors over events](#statistics-events). For this tab:

**PME.** The PME is ion based: the share of the counted ions that belong to a multiple event (in
*Ranged ions only*: among the ranged ions). As a ratio estimator over events,

$$\mathrm{PME} = \frac{\sum_e M_e}{\sum_e A_e},$$

with $A_e$ the counted ions of event $e$ and $M_e = A_e$ if its multiplicity is greater than 1,
otherwise $M_e = 0$. The error (`pme_err`) is the linearized variance of the appendix with these
$M_e$, $A_e$ and the factor $n_E/(n_E-1)$. In *Ranged ions only*, $A_e$ is the number of ranged ions
of the event, not its multiplicity; the formula applies unchanged.

**Ion count per multiplicity.** The $I_m$ ions of multiplicity $m$ are a sum over independent
events. Their error is $\sqrt{\sum_{e:m_e=m} A_e^2}$, which is $m\sqrt{N_m}$ when all ions are
counted ($N_m$ the number of events), not $\sqrt{I_m}$. The event counts keep $\sqrt{N_m}$ (Poisson).
The fractions carry no error of their own.

**Corrected PME.** It is a function of the observed event counts $N_k$ through $T = R^{-1} N$. Its
statistical error is propagated analytically: with the gradient
$\partial\mathrm{PME}/\partial T_n = n \cdot ([n \gt 1] - \mathrm{PME})/\sum_n n T_n$, the
contribution of an observed event of multiplicity $k$ is the component $w_k$ of
$w = R^{-\mathsf T} \cdot \nabla_T \mathrm{PME}$, and the variance is
$n_E/(n_E-1) \cdot \sum_k N_k w_k^2$ (for $R = I$ exactly the formula above). The total error is the
quadratic sum of this statistical part and the efficiency part (half the difference of the PME at
ε ∓ its uncertainty); the two are independent. The dead-time bias is systematic and in neither.

**Validation.** On synthetic data with a known event structure ([test_multiplicity_errors.py](../tests/test_multiplicity_errors.py),
400 datasets of about 3000 events each), the analytical error agrees with the spread across the
datasets: over ten seeds, the ratio of analytical error to spread lay between 0.92 and 1.08 for the
PME, the ion counts, *Ranged ions only* and the corrected PME (the method's own spread is about
0.03); the binomial error came to 0.72 to 0.84. The analytical errors were also checked against a
bootstrap over events on measured data. At multiplicity 1 a bootstrap
is smaller than the error shown, because it holds the total number of events fixed (multinomial,
$\sqrt{N_m(1-p_m)}$), whereas the error shown is Poisson-like, as for the event counts.

<a id="multiplicity-split-events"></a>

#### Events split across pulses

**What can happen.** The event in the pulse directly after a large event can be no event of its
own but the rest of it: it continues the flight times of the event before, all its hits later than
the last hit of that event, often starting within tens of nanoseconds of it. Two pulses know nothing
of each other's flight times, so such a pair is one burst that the acquisition wrote as two events
with the same time base, and the pulse gap of 1 between them (`pslep = 1`) is not a pulse. The
first part then lacks its late, heavy ions and the second carries them. Such splits make a step in
the multiplicity distribution at large multiplicities ([conditioning](#multiplicity-conditioning)),
which the efficiency correction cannot treat: it is not a loss of single ions. This was found on
measured data (study not yet published); the diagnosis below checks a dataset for it: the share of
following events in the next pulse that lie entirely after the event before, or start within the
window after its last hit, against a shuffled control.

**The diagnosis** (`lime_apt.analysis.split_events.split_event_diagnosis`) joins no events and
changes no other analysis. Per class of the multiplicity of the event before (1, 2–4, 5–7, 8, 9,
≥ 10):

- the share of events whose following event is in the next pulse;
- for those pairs the difference
  $\Delta = t_{\text{first}}(\text{following event}) - t_{\text{last}}(\text{event before})$ of the
  flight times: its histogram, the share with $\Delta \gt 0$ ("entirely later"), the share with
  $0 \le \Delta \lt X$ ("starts after", $X$ = **Window**) and the share with $-X \le \Delta \lt 0$
  ("starts before");
- the same for two controls. *Shuffled:* each event before with the following event of another
  pair of the class, taken from the same twentieth of the measurement (the flight time of a given
  ion drifts with the voltage, so a partner from anywhere in the run would understate chance
  coincidences: with partners from anywhere the control's share within 50 ns came out at little
  more than half of that with partners from the same twentieth, and finer divisions changed
  nothing); five mixes, averaged. *Later:* following events 2 to 10 pulses after the event before,
  which no splitting can produce;
- the **excess** of "starts after" over the shuffled control, with its standard error over the
  twenty blocks of events;
- per multiplicity, the share of ions with a flight time above the 90 % quantile of all ions.

Where the signature is there, the excess is a lower bound of the share of following events that are
second parts of a split burst: a second part may start later than $X$, and the shuffled control is
itself raised by the split bursts, because its following events include the second parts, which
start late.

**Consequences.** The multiplicity table, the PME, the succession matrix
([Succession](#succession)), the successive single events of [Pair correlation](#pair-correlation)
and the pulse statistics all count the two parts of a split burst as two events and the gap of 1
between them as a pulse. LIME joins nothing: the condition "next pulse, entirely later" alone is
also met by chance in more than half of the shuffled pairs, so a single split burst cannot be told
from a chance pair.

**Effect on the PME.** Split bursts make the PME too low. The PME is the share of ions in multiple
events, so a split changes it only where a part that was cut off is a single ion, which is then
counted as a single event; a burst split into two multiple events changes the multiplicity
distribution and leaves the PME as it is. The same study bounded the effect by joining the pairs
again (study not yet published): "at most" joins every pair whose following event is in the next pulse and entirely
later, far more than were split; "at least" joins, per class, only as many as the excess says, drawn
at random, five seeds. Hits that may be lost in a split are in neither bound.

**Mechanism.** A follow-up study on measured data (study not yet published) tested the idea that the acquisition
takes at most about eight hits per pulse and writes the rest into the record of the next pulse: do
the ions of the second part lie on the mass peaks when their flight time is measured from the
original pulse, is the point of the split a fixed time or a fixed number of hits, and does joining
the split pairs, with the chance pairs taken out by the control, make the multiplicity distribution
smooth? LIME corrects nothing on purpose: a correction needs the rule that splits a record and the
pairs it split, and one built on an assumed limit would replace a known, diagnosed artifact by an
unknown one.

<a id="multiplicity-dissociation"></a>

#### The PME without in-flight dissociation

`lime_apt.analysis.dissociation.pme_without_dissociation`,
`lime_apt.analysis.dissociation.pme_without_assigned_channels`

A molecular ion that splits in flight into two charged fragments turns one detected ion into two: a
single event becomes a double, a double a triple. How the decays are found and counted (the decay
track, the channels of the range file, the excess pairs per channel, the sector and its acceptance)
is explained in the Saxey chapter ([In-flight dissociation](#saxey-dissociation)). This section is
what the tile does with them.

**Taking the decays back.** With $D_m$ the decays in the observed events of $m$ ions, $M$ the ions
in multiple events and $T$ all ions,

$$\mathrm{PME}' = \frac{M - 2D_2 - \sum_{m \ge 3} D_m}{T - \sum_m D_m}.$$

A decayed double is a single event (ions in multiple events −2, ions −1), a decay in a larger event
one ion less (−1, −1). At a PME of about two thirds a decay in a double therefore weighs four times
as much as one in a larger event. The error is taken over the event groups of the counting, PME and
decays together (per group the linearized residual
$(M_g - 2d_{2,g} - \sum_m d_{m,g} - \mathrm{PME}'(T_g - \sum_m d_{m,g}))/T'$, the gain taken as
exact); without decays it is the PME's own error. The uncertainty of the acceptance is not in it.

**What PME′ takes out, and what not.** Only decays into two detected charged fragments at
0.05 < α < 0.95 (α: the share of the tip potential still ahead at the decay, 1 at the tip). Decays at
the tip, in the node of the two peaks, cannot be told from co-evaporation and stay in; with a short
lifetime they would be most decays. Correlated pairs that are not decays are taken out as if they
were. PME′ is therefore neither an upper nor a lower bound of the PME without dissociation, and the
direction of its error is not known.

**The large number: assigned channels only** (`pme_without_assigned_channels`). The same
PME′ with $D_2$ and $D_3$ the corrected track excess of the channels rated track-like in the
doubles (`assigned_channels`), summed over the doubles and, for the same channels, over the triples.
These sums are corrected for acceptance step by step along each track (the excess of a step divided
by the share of it visible beside the peak lines); steps less than half visible are left out, not
extrapolated, and nothing else is divided, so no acceptance for the whole dataset enters.
`decay_channel_excess` keeps each channel's track excess per event group, so the error is over the
same groups, channels and PME together. On synthetic data the sum over the channels is recovered to
about 10 %. The value tends to take out too few decays: decays at the nodes, parents not in the range
file, the excess off the peaks away from the assigned tracks and the part of each decay the
event-mixing control takes back are not in it. The per-channel split is not specific in a dense
isotope pattern; the sum is. Channels found beyond the range file by the track searches of the
Saxey tab are not used: they can be biased upward by delayed pairs.

**The value below: whole sector excess taken out.** The sector's excess in doubles and triples,
divided by the acceptance from random tracks and corrected for what the control takes back
([sector](#saxey-sector)), gives $D_2$ and $D_3$. Everything correlated in the sector is taken out,
decay or not. Pairs with both ions heavier than their peak are not counted: most of them are pairs
delayed together (correlated delayed evaporation), though about an eighth of a random decay track
lies there too. The hint line is decided by the effect on the PME (more than 3 statistical errors),
not by the significance of the doubles' sector excess alone, which can be significant for a shift of
the PME far below its error.

**Further values: events of four or more ions.** The sector's decays in events of every
multiplicity, with the decays per multiplicity and their saturation (the excess over the largest
excess any number of decays gives; near 1 the decays are no longer determined). It rests on two
independence assumptions. The other ions of an event are taken as independent of the decays and of
each other; the data need not bear that out: ions off the peaks can be clustered, with pairs of
them more often in the real events than in the control. Doubles have no other
ions and triples one, so it matters little there; from four ions on it carries the result, and the
number there is not a measurement. Decays in the same event are taken as independent of each other:
from about six ions on an event also holds several decays whose fragments pair with each other, and
the number is rather too high; where the multiplicity distribution has a step (events cut off), the
control compares cut events. A multiplicity class is left out, and listed with the reason, if fewer
than half its events have a partner of the same multiplicity in the control or if its excess is
larger than any number of decays explains.

**Before the efficiency correction.** Every decayed event of multiplicity $m$ is moved down by one
($N_m - D_m + D_{m+1}$; $N_1 + D_2$), the decays of the class above 12 are split over its
multiplicities by their event counts, and the counts are then corrected as above, with the
efficiency of the dataset. The statistical error is the corrected PME's ($w = R^{-\mathsf T}
\nabla\mathrm{PME}$ per event) with $w_{m-1} - w_m$ per moved decay and group; the efficiency part as
above. A decay is moved only if both $m$ and $m-1$ are observed multiplicities; otherwise it is not
moved (and contributes no $w_{m-1} - w_m$), while the uncorrected PME′ counts it, a corner case
above a gap in the observed distribution. PME′ itself does not depend on how the decays are spread
over the events; the multiplicity distribution does: with several decays per event fewer events
move, but further.

This bookkeeping treats a decayed parent as one particle detected with probability ε; in fact both
fragments are detected only with probability ε². $D$ observed decays stand for $D/\varepsilon^2$
decayed parents, of which $D/\varepsilon$ would have been detected without the decay. The
bookkeeping takes $D$ back and leaves the $2D(1-\varepsilon)/\varepsilon$ decays with one detected
fragment as one ion each: together $(2-\varepsilon)/\varepsilon$ "detected parents" per $D$, too
many by the factor $2-\varepsilon$ (1.20 at ε = 0.80, 1.45 at ε = 0.55). With a few percent of
decays that stays small, but at ε = 0.55 it is not negligible against the stated error.

**Run time.** The sector is computed first (every multiplicity against its own event-mixing
control) and its value shows as soon as it is done; counting the decay channels follows and takes
minutes on the largest datasets. The counts and the acceptance are kept per dataset,
peak width and species selection, so a change of ε only redoes PME′.

<a id="multiplicity-limits"></a>

#### Limits

- All figures are observed figures: thinned by the detection efficiency, and comparable between
  instruments only after the correction.
- The corrected PME is a lower limit (dead time); the corrected counts above about m = 4 are
  unreliable on data with a step at the upper end.
- Split bursts make the PME slightly too low; the program diagnoses them and corrects nothing.
- *Reranged* is biased and not comparable with published values.
- The dissociation estimate is not a bound in either direction.
- The largest uncertainty of the ranged variants is usually not statistical but the range
  boundaries ([Errors over events](#statistics-range-boundaries)).

<a id="multiplicity-export"></a>

### Export

- **Export plot…** (the button in the chart's top right corner, or right click on the chart): the
  bar chart as PNG, SVG or PDF, with line width and font size in points
  ([Exporting plots](#getting-started-export)). The file records the variant, whether the correction
  was on, ε and its uncertainty (always, since the efficiency belongs to the dataset), n_max,
  **Reliable up to m**, and, if the dissociation tile is shown, everything it was computed with and
  its values.
- **Export data…** (same menus): the chart's data as CSV. The observed ion counts and their errors;
  the corrected ion counts (corrected event count × multiplicity) at their multiplicity (not beside
  it, as drawn), at their true value where a bar is cut off at the top, negative ones too, with a
  column `reliable` (`false` above **Reliable up to m**).
- The plots of *Events split across pulses* (the histogram and the late-ion curve) have their own
  export buttons.
- The tables have no export of their own; Ctrl+C or a right click copies their cells as text
  ([Copying tables](#getting-started-copy-tables)).

<a id="pulse-statistics"></a>

## 5. Pulse statistics

<a id="pulse-statistics-what"></a>

### What it shows

How many pulses lie between one event and the next, and how many ions a pulse yields on average.
The tab shows

- the **mean ion detection rate** at the top: the number of ions over the number of pulses of the
  whole acquisition, as a percentage and in ions per pulse, with both counts,
- the **pulse-gap histogram**: for every event, the number of pulses since the previous event
  (pulses that produced no detected ion included), on a logarithmic y-axis.

It needs no range file.

<img src="user_guide/img/pulse_statistics_light.png" width="922" alt="The Pulse statistics tab: the mean ion detection rate in a highlighted box, the bin width control set to auto, and the histogram of pulses since the previous event on a logarithmic y-axis, falling along a straight line.">

*The Pulse statistics tab on the synthetic dataset, whose events come at a constant rate: the
histogram falls along a straight line on the logarithmic axis.*

<a id="pulse-statistics-how"></a>

### How to use it

1. Load a dataset ([Loading data](#getting-started-loading)) and open the tab **Pulse statistics**.
   It computes at once, also before the tab is shown.
2. Read the detection rate at the top.
3. Look at the shape of the histogram ([Reading the result](#pulse-statistics-reading)). Drag a
   rectangle to zoom in, e.g. on the first few pulses; drag below the x-axis or beside the y-axis to
   zoom that axis alone; Ctrl + mouse wheel zooms, the right mouse button drags the view, and a
   double click (or **Reset zoom**) shows everything again.
4. For a smoother histogram of a small dataset, or to see the long tail, set a larger **Bin width**.
   The histogram is binned again from the gaps already computed; nothing else is computed.

<a id="pulse-statistics-settings"></a>

### Settings

"Remembered" means the program restores the value the next time the tab opens, for every dataset
([Remembered settings](#getting-started-remembered)); **Reset to defaults** sets it back to its
default.

| Setting | Default | Remembered | What it does |
|---|---|---|---|
| **Bin width** | auto | yes | How many pulses a bar of the histogram covers. *auto* (the lowest step, 0) is one pulse per bar, or as many as keep the histogram within 500 bars when an acquisition pause makes one gap very long. A width you set is raised to that same least width where it would give more than 500 bars. Range up to 1 000 000 pulses. Wider bars smooth the histogram; they change neither the events nor the detection rate. |
| **Reset zoom** | – | – | Shows the whole histogram again (or double-click the plot). The zoom is not remembered. |

The x-axis has ticks on whole numbers of pulses only. Neither axis can be moved below 0.

<a id="pulse-statistics-reading"></a>

### Reading the result

- **A straight line on the logarithmic axis** is what a constant rate gives: if every pulse starts
  an event with the same small probability $p$, independently of the pulses before, the gap $k$
  has the probability $(1-p)^{k-1}p$, a geometric distribution, whose logarithm falls linearly
  with $k$. The slope is $\ln(1-p) \approx -p$.
- **A bend or two slopes** mean the rate was not constant: the voltage or the laser energy was
  readjusted, or the evaporation changed with the specimen. The histogram mixes all parts of the
  acquisition; it cannot say when the rate changed.
- **An excess at a gap of 1** (directly successive pulses) above the line through the next gaps
  means events follow each other more often than chance would give. One cause is in the
  acquisition, not the specimen: after a large event the acquisition can write the rest of the
  burst as a new event in the next pulse. **Events split across pulses** in the Multiplicity tab
  measures that on this dataset ([Events split across pulses](#multiplicity-split-events)).
- **A long, sparse tail** far beyond the line is pauses of the acquisition; one pause can be
  thousands of pulses. *auto* then makes the bars wider so that the histogram stays within 500
  bars.
- **The detection rate is not the detection efficiency.** The rate is a property of this
  measurement: it follows from the standing voltage and the pulse rate and fraction the operator
  set. The detection efficiency is a fixed property of the instrument, the fraction of the
  evaporated ions it detects ([Comparability between instruments](#multiplicity-comparability)).
  The two are not comparable, and the rate says nothing about the efficiency.

<a id="pulse-statistics-method"></a>

### Method details

<a id="pulse-statistics-pslep"></a>

#### The pslep convention

`pslep` (the field of the `.epos` file) counts the pulses since the previous
event and is set only at the first ion of an event; following ions have 0.
On a first ion it is a positive count, except perhaps at the very first event
of the file, which has no predecessor (this was also checked on measured data). **Events in directly successive pulses thus have
`pslep = 1`.** The converse does not always hold: after a large event the
acquisition can write the rest of the burst as a new event with `pslep = 1`
([Events split across pulses](#multiplicity-split-events)).

Mode 2 of the pair correlation ([Mode 2](#pair-correlation-mode-2)) needs the
**raw** field. The forward-filled version used when binning by pulse gap (the
Correlations tab does this: every ion of an event gets the value of its first
ion) repeats the value on all following ions; the analysis function therefore
rejects it with an error instead of silently evaluating it wrongly.

<a id="pulse-statistics-event-index"></a>

#### Pulses and events

Because `pslep` is non-zero only for the
first ion of an event, `np.cumsum(pslep)` automatically yields a pulse count
that stays constant within an event and increases at every new event by the
number of pulses elapsed. No analysis uses this pulse count at present.

<a id="pulse-statistics-histogram"></a>

#### The histogram and the detection rate

`lime_apt.analysis.spectrum.pulse_statistics` takes, for every event, the `pslep`
of its first ion: the pulse gap of that event. The histogram counts events, not
ions; an event of five ions is one entry. Its bars start at 0 and are one pulse
wide, unless that would make more than 500 of them; then they are as wide as
needed to stay within 500 (`_pulse_gap_histogram` in the view). A bin width set
by hand is never narrower than that. The gap of the first event of the file is
whatever the file records for it.

The **mean ion detection rate** is the number of ions divided by the sum of the
pulse gaps of all events, i.e. by the pulses from the start of the acquisition
to its last event, the pulses without any detected ion included. It is a mean
over the whole acquisition and counts ions, not events: the rate of events per
pulse is lower by the mean event size.

<a id="pulse-statistics-export"></a>

### Export

- **Export plot…** (the button in the plot's top right corner, or right click on the plot): the
  histogram as PNG, SVG or PDF ([Exporting plots](#getting-started-export)). The file records that
  every event counts with the pulse gap of its first ion, the bin width in pulses and the
  logarithmic y-axis.
- **Export data…** (same menus): the histogram as CSV, one row per bar (`x_low`, `x_high`, `y`), the
  event counts as counted, not their logarithm.
- The detection rate is not part of the export; it is in the box at the top.

<a id="dead-time"></a>

## 6. Dead time

<a id="dead-time-what"></a>

### What it shows

Whether the detector loses one of two hits that arrive close together in time and space. For every
pair of ions of the same event the tab counts their **distance on the detector** (mm, x-axis) and
their **time-of-flight difference** (ns, y-axis, the later ion minus the earlier one) into a 2D
histogram, drawn as an image with a color bar of the counts. A detector with a dead time leaves an
empty region at small time differences: pairs that would lie there were recorded as one hit, or not
at all.

It needs no range file.

<img src="user_guide/img/dead_time_light.png" width="922" alt="The Dead time tab: multiplicity, Maximum ToF difference, bins, logarithmic color scale and color range controls at the top, and the image of pair counts over detector distance and ToF difference, empty in a wedge below a line from about 4 ns at distance 0 to 0 ns at 8 mm.">

*The Dead time tab on the variant of the synthetic dataset with a simulated dead time: 4 ns for two
hits at the same place, falling linearly to 0 at 8 mm apart. The empty wedge at the bottom left is
that dead time ([About the screenshots](#appendix-screenshots)).*

<a id="dead-time-how"></a>

### How to use it

1. Load a dataset ([Loading data](#getting-started-loading)) and open the tab **Dead time**. It
   computes when it is shown for the first time; the pairs of ions within events are formed once
   per dataset and shared with the Saxey and Pair correlation tabs.
2. Look at the bottom of the image: the region at small ToF difference, and how far it reaches
   along the distance ([Reading the result](#dead-time-reading)).
3. Drag a rectangle to zoom into the corner at small distance and small time difference; drag below
   or beside an axis to zoom that axis alone. **Reset zoom** or a double click shows the whole image.
4. To see how the effect depends on the size of the events, restrict the **Multiplicity** (one
   multiplicity: *from* = *to*).
5. For a finer image of the first nanoseconds, lower **Maximum ToF difference** or raise **Bins**; to see every
   pair, set **Maximum ToF difference** to *auto (full range)*.
6. Adjust the color range on the color bar: drag its handles or click into it; a double click on
   the bar resets it. **Color min** and **max** set the same in counts.

<a id="dead-time-settings"></a>

### Settings

"Remembered" means the program restores the value the next time the tab opens, for every dataset
([Remembered settings](#getting-started-remembered)); **Reset to defaults** sets every remembered
setting of this tab back to its default. Number fields take a point as the decimal separator,
whatever the language of Windows.

| Setting | Default | Remembered | What it does |
|---|---|---|---|
| **Multiplicity** (*from* … *to*) | 2 to the largest multiplicity of the dataset | yes | Only pairs from events of these multiplicities. The full range is the default and is not stored; a remembered range beyond this dataset's largest multiplicity falls back to it. |
| **Maximum ToF difference** | 11.00 ns | yes | Upper end of the ToF-difference axis; pairs with a larger difference are left out. The same number of bins is spread over 0 to this value, so a smaller value gives finer bins where the dead time acts. *auto (full range)* (the lowest step) takes every pair, up to the largest difference in the data. |
| **Bins** | 150 | yes | Number of bins of each axis. Range 10 to 2000. |
| **Logarithmic color scale** | on | yes | Colors follow the logarithm of the pair counts. Off: linear from 1 count to the same upper end, so the many sparsely filled bins stay in the lowest colors. Bins without a pair are left empty on both scales. Only the display changes. |
| **Color min**, **max** | auto | no | The ends of the color scale, in counts. *auto* is the data's own range. The handles of the color bar set the same. |
| **Reset zoom** | – | – | Shows the whole image again (or double-click the plot). The zoom is not remembered. |

The multiplicity, Maximum ToF difference and Bins are grayed out while the histogram is computed. Neither
axis can be moved below 0.

<a id="dead-time-reading"></a>

### Reading the result

- **The empty region at the bottom** is the dead time: two hits closer in time than the detector
  can separate. Its upper edge is the shortest time difference at which the detector still
  registers both. A dead time that is the same at every distance gives a horizontal edge.
- **A wedge** — the empty region widest at small distance and narrowing to nothing at larger
  distances — is what a delay-line detector shows: whether it separates two hits depends on the
  distance of the hits as well as on their time difference
  ([Dead-time analysis: direct evidence](#dead-time-evidence)).
- **An overshoot** just above the edge — more pairs than further up — is the recovery after the dead
  time.
- **Which pairs lie here.** The ToF difference of two ions of different mass is large (tens to
  hundreds of ns); within the default 11 ns lie mostly pairs of the same or nearly the same
  mass-to-charge ratio. These are the pairs the dead time loses, which is why it shows as a deficit
  of repeated species elsewhere: the self nodes of the Saxey histogram
  ([Interpretation of the significance display](#saxey-significance)) and pure repetitions in the
  co-evaporation analysis ([Co-evaporation: reading the result](#coevaporation-reading)).
- **Consequences for the multiplicity.** A lost hit makes an event one ion smaller. The loss is
  correlated within events and largest for large events, so the correction for the detection
  efficiency, which assumes independent losses, underestimates the true multiplicity
  ([Dead time](#multiplicity-dead-time) in the Multiplicity chapter).
- **The time difference is not corrected.** It is the difference of the raw times of flight of
  the file, without the voltage or flight-path correction the mass-to-charge ratio has.

<a id="dead-time-method"></a>

### Method details

<a id="dead-time-histogram"></a>

#### The histogram

`lime_apt.analysis.detector.dead_time_histogram` takes every pair of ions within an event (an
event of $m$ ions has $m(m-1)/2$ pairs; `lime_apt.core.pairs.event_pairs`), optionally only those of
events in the chosen multiplicity range. For a pair $(i, j)$, $i$ before $j$ in the file, the
distance is $\sqrt{(x_i - x_j)^2 + (y_i - y_j)^2}$ of the detector coordinates in mm, and the time
difference is $t_j - t_i$ of the raw times of flight, signed, not its absolute value. The ions of an
event are stored in the order of their time of flight, so the difference is not negative, and an
asymmetric recovery after the dead time is not folded onto itself.

The distance axis runs from the smallest to the largest distance of the pairs, in **Bins** equal
bins. The time axis runs from 0 to **Maximum ToF difference**, in as many bins; pairs beyond it are left out.
With *auto* it runs over the whole range of the differences. The counts are whole numbers of pairs,
counted in blocks of pairs so that the memory does not grow with the dataset.

<a id="dead-time-evidence"></a>

#### Dead-time analysis: direct evidence

Unlike the pair correlation ([Pair correlation: method details](#pair-correlation-method)),
the dead-time histogram is not a control-group method but a direct count ([Peng et al. 2018](#ref-peng-2018)): if the detector lacks the resolving power for two hits that lie too
close together in time, this must show up as an empty region at small
time-of-flight difference.

For a detector with a delay line this empty region can be
**wedge-shaped** rather than a sharp, distance-independent boundary: widest at
small detector distance and narrowing to zero at a distance of a few
millimeters, as in the synthetic dataset of the picture above.

A possible reason is how such a detector reads out ([Meisenkothen et al. 2015](#ref-meisenkothen-2015)):
the hit position on a delay line is determined from the transit-time difference of the signal to its
two ends, not measured directly. Whether the electronics separate two hits as two then depends on
the transit-time difference on the line, which follows from both the spatial distance of the hits
and their time-of-flight difference: hits close together would have to be further apart in time to
be resolved, hits far apart on the line less. A wedge would then follow from the read-out principle;
a detector without a delay line need not show one.

Immediately after the empty region an overshoot
can follow — the recovery after the dead time: if the electronics are briefly
blocked by a first hit, hits in the subsequent window are counted above the
expectation before the count rate settles back to the normal level.

This documents the same effect from three independent directions: the
**deficit of pure repetitions of the same species** in the co-evaporation
analysis ([Co-evaporation: reading the result](#coevaporation-reading)), the **negative significance at the self crossings**
in the correlation-normalized Saxey histogram ([The correlation-normalized histogram](#saxey-normalized), [Interpretation of the significance display](#saxey-significance)) and now the
**dead time directly**, without the detour via masses or species pairs.

<a id="dead-time-export"></a>

### Export

- **Export plot…** (the button in the plot's top right corner, or right click on the plot): the image
  with its color bar as PNG, SVG or PDF; in SVG and PDF the image is embedded as a lossless raster,
  axes and text stay vectors ([Exporting plots](#getting-started-export)). The file records the
  multiplicity range, Maximum ToF difference, the bins, the color scale and its range, that all pairs of ions
  within the events are used, and that the detector coordinates are taken as recorded (no
  dithering).
- **Export data…** (same menus): the histogram as CSV, one row per bin (`x_low`, `x_high`, `y_low`,
  `y_high`, `value`), the value in pair counts whatever the color scale; a bin without a pair is 0
  ([Exporting the data](#export-data)).

<a id="saxey"></a>

## 7. Saxey correlation

<a id="saxey-what"></a>

### What it shows

Which ions arrive together in one event, by their mass-to-charge ratios. For every pair of ions of a
multiple event the tab counts one entry at (m1/n, m2/n) and one at (m2/n, m1/n): a 2D histogram
symmetric about the diagonal, drawn as an image with a color bar. It shows

- in the mode **Raw counts** the pair counts on a logarithmic color scale: every frequent species
  is a line across the map, two species that evaporate together a bright **node** where their
  lines cross;
- in the mode **Significance** the excess of real pairs over an event-mixing control, in standard
  deviations on a diverging scale centered on 0: what occurs together more (red) or less (blue)
  often than in unrelated neighboring events
  ([The correlation-normalized histogram](#saxey-normalized));
- on request the **ranges** of the range file as colored bands, and the **decay tracks**: the curves
  on which the two fragments of a molecular ion land when it splits in flight
  ([In-flight dissociation](#saxey-dissociation));
- beside the plot, the section **Decay channels**: for every two-body decay channel of the range
  file the excess pairs on its track, at its node and at its parent end, with a rating and a bar
  chart, and two searches for tracks the range file does not list. The channels it rates
  *track-like* are what the Multiplicity tab takes out for its PME without in-flight dissociation
  ([The PME without in-flight dissociation](#multiplicity-dissociation)).

The histogram needs no range file; the bands, the tracks and the section need one.

<img src="user_guide/img/saxey_overview_light.png" width="922" alt="The Saxey tab in raw counts from 0 to 130 Da: bright lines at the peaks of Al, Co, CoNb2+ and Nb across the map, nodes where they cross, and a thin curve from the node of Co and Nb to the diagonal at 75.9 Da, the decay track of CoNb2+, with its number 1.">

*Raw counts on the synthetic dataset, mass range set to 0–130 Da, **Show decay tracks** on. The
lines are the four ranged species paired with everything, the background the pairs with
unranged ions. Between the node of Co⁺ and Nb⁺ and the diagonal at the m/n of CoNb²⁺ the 6000
decays put into the dataset lie on a curve; the decay track of the channel CoNb²⁺ → Co⁺ + Nb⁺ is
drawn over it above the diagonal, thin while the channel is not counted.*

<a id="saxey-how"></a>

### How to use it

1. Load a dataset, with its range file for the bands, tracks and channels
   ([Loading data](#getting-started-loading)), and open the tab **Saxey**. It computes when it is
   shown for the first time; the status bar shows a spinner while it runs. The pairs of ions within
   events are formed once per dataset and shared with the Dead time and Pair correlation tabs.
2. Set the **Mass range** to the range of your spectrum: the default, 0 to 500 Da, leaves most of
   the map empty for a spectrum that ends at 120 Da. Set the **Bin width**; finer bins resolve the
   tracks better but hold fewer pairs each.
3. Read the raw map ([Reading the result](#saxey-reading)). Switch **Mode** to *Significance* to see
   what occurs together more often than chance; it takes longer, since the control histograms are
   built first. The controls stay usable meanwhile; a newer setting replaces the computation that
   runs.
4. Tick **Show ranges** to see which line belongs to which species; rest the mouse on a band for its
   species and mass range.
5. Tick **Show decay tracks**. Rest the mouse on a curve for its decay equation.
6. Open **Decay channels** with its button in the control row: the section opens beside the plot
   (drag the divider to share the width). Press **Compute** to count the excess pairs of every
   channel; this takes minutes on a large dataset and can be cancelled. Click a row to highlight its
   track; the **Show** column chooses which tracks are drawn.
7. Optionally press **Search tracks with a parent not in the range file (slow)**, and below it
   **Search tracks with an unranged fragment (slow)**
   ([Candidates and structures](#saxey-reading-searches)).
8. Drag a rectangle to zoom in; the rectangle is made square, so the map stays square. The right
   mouse button drags the view; **Reset zoom** or a double click shows the whole mass range again.
   Drag the handles of the color bar or click into it to set the color range; a double click on the
   bar resets it.
9. Export the map or the bar chart with the button in a plot's top right corner, or with a right
   click on it ([Export](#saxey-export)).

The section **Decay channels** and the Multiplicity tab's tile *PME without in-flight
dissociation* share one count: whichever asks first counts, the other waits for it and shows the
same result. The same holds for the two searches.

<a id="saxey-settings"></a>

### Settings

"Remembered" means the program restores the value the next time the tab opens, for every dataset
([Remembered settings](#getting-started-remembered)); **Reset to defaults** sets every remembered
setting of this tab back to its default. Number fields take a point as the decimal separator,
whatever the language of Windows. The mass range, the ranges, the channels and everything that
depends on the range file or the dataset are deliberately not remembered.

| Setting | Default | Remembered | What it does |
|---|---|---|---|
| **Mode** | Raw counts (log scale) | yes | *Raw counts*: the pair histogram, logarithmic colors. *Significance vs. event-mixing control (slower)*: the excess over the control in standard deviations ([method](#saxey-normalized)); the control histograms are built first. |
| **Color scale** | RdBu_r (blue – white – red) in the light theme, berlin (blue – black – red) in the dark one | yes, once chosen | Only in *Significance*. Diverging scales only (RdBu_r, berlin, PiYG, PRGn, seismic, coolwarm), each with a neutral center, so the sign of a deviation stays readable. Until a scale is chosen it follows the theme. |
| **Mass range** (*from* … *to*) | 0.0 to 500.0 Da | no | The m/n range of both axes. Pairs with an ion outside it are not counted. Range 0 to 5000 Da. |
| **Bin width** | 0.500 Da | yes | Width of a bin on both axes. The map has (range / width)² bins: 1000 × 1000 at the defaults. Range 0.001 to 50 Da. |
| **Show ranges** | off | no | Every range of the range file as a band on both axes, in its species' color; only the species selected in the species list. Needs a range file. |
| **Show decay tracks** | off | yes | The decay track of every two-body decay channel the range file allows, above the diagonal only, numbered; a rest of the mouse on a curve shows its decay equation ([the curves](#saxey-channels)). Until the channels are counted every curve is thin and faint; after the count only the channels with signal are drawn, unless their marks were changed by hand. |
| **Color min**, **max** (*Raw counts*) / **Color ±** (*Significance*) | auto | no | The ends of the color scale, in counts, or its half-width in σ (symmetric about 0). *auto*: from the 0.5 % to the 99.5 % point of the occupied bins, or the 99.5 % point of the absolute significance, so a few extreme bins (a frequent species with itself) do not set the scale. The handles of the color bar set the same. |
| **Reset zoom** | – | – | Shows the whole mass range again (or double-click the plot). The zoom is not remembered. |

In the section **Decay channels**:

| Setting | Default | Remembered | What it does |
|---|---|---|---|
| **FWHM/m** | auto | no | The relative peak width F, the unit of every distance of the count (band, side bands, node and parent-end radius, peak-line veto). *auto* (the lowest step, or the **Auto** button) estimates it from the dataset: the median width of the single-isotope peaks of atomic ions; the line below says from which peaks and with what spread. One value per dataset, shared with the Multiplicity tab's tile. Range 0.1 to 50 × 10⁻³. After a count a change counts again by itself. |
| **Compute** / **Cancel** | – | – | Counts the excess pairs of every channel for the FWHM/m shown (minutes on the largest datasets). A result already counted for these settings is shown at once; opening the section counts nothing. |
| **All** / **None** / **Only channels with signal** | – | – | Which tracks are drawn: every channel, none, or those rated track-like, concentrated or borderline in the doubles (after a count; it also turns **Show decay tracks** on). |
| **Show** (first column) | after a count: the channels with signal | no | Draws or hides one channel's track; the mark in a parent's header row all of its channels. Only the drawing: the counts, the bar chart and the Multiplicity tile always use every channel. |
| **Search tracks with a parent not in the range file (slow)** | – | – | Stage A: pairs of ions of the range file whose parent is not in it, counted like the known channels, with a threshold from null samples ([method](#saxey-parent-outside)). Minutes for a few million ions, much longer for 100 million. |
| **Show candidate tracks** | after a search: the candidates found | no | All candidate tracks on or off, dashed and numbered ?1, ?2, …; each has its own mark in the list. |
| **Search tracks with an unranged fragment (slow)** | – | – | Stage B: tracks of which a fragment is not in the range file, without a list to start from ([method](#saxey-unranged-fragment)). Runs stage A first if it has not run. |
| **Show structure tracks** | after a search: every structure listed | no | The first formula's track of every structure, dashed and numbered B1, B2, …; each has its own mark. |
| **m/n from** … **to** | from the 0.1 % to the 99.9 % quantile of the m/n of the ions of double events, the upper bound at least 1000 Da | no | The m/n range of stage B's pair map. It fixes the map's grid, so the threshold and the significances change slightly with it; a narrower range is faster. Read again for every dataset. |
| **Elements** | those that make up at least 1 % of the ranged atoms | no | The elements stage B builds its formulas from. Each further element multiplies the number of channels and the run time; a trace element adds ambiguity. |
| **Count selected exactly** | – | – | Counts the selected formula of a structure as the candidates are counted (band, side bands, acceptance), on its own; the same is **Count this formula exactly** in the right-click menu of a row of the list. Other formulas of the same structure are not counted with it, so they do not compete for its pairs. Seconds to minutes per formula. |

The width of the section beside the plot is kept, also from one session to the next.

<a id="saxey-reading"></a>

### Reading the result

<a id="saxey-reading-map"></a>

#### The map

- **Lines.** Every frequent species pairs with every other ion, so it shows as a line at its m/n
  across the whole map, horizontal and vertical. The background between the lines is pairs with
  unranged ions and with the background of the spectrum.
- **Nodes.** Where the lines of two species cross, their pairs lie: brighter than the two lines
  alone means the two often arrive together. In the raw map a node is mostly the product of how
  frequent the two species are; whether they arrive together more often than chance is what the
  significance shows.
- **Curves** from a node towards the diagonal are decay tracks: a molecular ion that split on the
  way, its two fragments at m/n values between their own peaks and the parent's
  ([The track](#saxey-track)).
- **Symmetric.** Every pair is counted on both sides of the diagonal. The decay tracks are drawn
  above it only, so the data beneath them can be compared on the other side.
- **The significance** is red where real pairs exceed the control and blue where they fall short.
  Over a large map isolated values of a few σ occur by chance. A line above the map says how many
  multiple events had no partner of their multiplicity within the control's window; they are left
  out of both histograms. How to read the patterns, and why a high significance is not a strong
  coupling: [Interpretation of the significance display](#saxey-significance).
- The color scale is set to the range of most bins (see *Color min*, *max* above): a few bins in
  the end colors are expected, not saturation of the data.

<a id="saxey-reading-channels"></a>

#### Decay channels

The line under FWHM/m says where F comes from (estimated, with the peaks used and their spread, or
entered) and, after a count, how many pairs of double events were used. The table has a header row
per parent ion (its color and line style on the map, its m/n) and a row per channel:

| Column | Meaning |
|---|---|
| Show | Whether its track is drawn. A channel without a track (a fragment at the parent's own m/n) has its mark locked. |
| # | Channel number, as on the map. |
| Channel | The two fragments, the one of lower m/q first; the tooltip has the decay equation. |
| Doubles | Corrected excess along the track in pairs of double events, and in σ; the error over events and the number of steps along the track evaluated are in the tooltip ([method](#saxey-excess)). |
| Band | Uncorrected excess in the band around the track: no veto, no side bands. |
| Node | Excess at the node, both fragments at their own peaks. Not a number of decays: a decay at the tip cannot be told from two fragments that evaporated together. |
| Parent end | Excess at the parent's m/n on the diagonal. Not a number of decays: the dead time loses one of two ions that arrive almost together. |
| Rating | From the doubles: *track-like* (at least 5σ, and still 3σ without its largest step), *concentrated* (5σ, but not without that step), *borderline* (3 to 5σ), *no signal*. |
| Triples, T. rating | The same for pairs of triple events. |

Until **Compute** has run the values read "–". Below the table the bar chart shows the corrected
track excess per channel, doubles and triples, with their errors. Below about 20 pairs a channel
cannot be told from nothing: on a dataset without any molecular ion, hypothetical channels reach
about that many by chance. In a dense isotope pattern the sum over the channels is reliable to
about 10 %, the split over single channels is not ([Excess pairs per channel](#saxey-excess)).

<img src="user_guide/img/saxey_decay_channels_light.png" width="1122" alt="The Saxey tab in significance mode with the section Decay channels open beside the plot: FWHM/m estimated from three peaks, the table with the parent CoNb2+ and its channel 1 to Co+ and Nb+, about 5500 excess pairs on the track at over 70 sigma, and the track drawn in orange above the diagonal over the red excess below it.">

*Significance with **Decay channels** counted, on the synthetic dataset: the one channel of its
range file, CoNb²⁺ → Co⁺ + Nb⁺, is track-like with about 5500 excess pairs on its track. Above the
diagonal its track is drawn in its parent's color; below it the excess of the decays shows red on
the same curve.*

**The relation to the Multiplicity tab.** The tile *PME without in-flight dissociation* takes out
the decays of the channels rated track-like here, at the same FWHM/m; its upper estimate takes out
the whole excess of the sector between the peak lines ([The sector estimate](#saxey-sector)). Both
tabs show the same count ([The PME without in-flight dissociation](#multiplicity-dissociation)).

<a id="saxey-reading-searches"></a>

#### Candidates and structures

**Search tracks with a parent not in the range file** lists every candidate it counted, sorted by
significance (click a header to sort by another column; rows without signal are gray): the
candidate (parent → fragments), the parent's m/n, the corrected track excess, its significance, the
steps evaluated, the rating, the **Mirror test** (excess on the track minus excess on its mirror
image: a hint, not a criterion), the significance in the three null samples, whether it is
**Found** (above the threshold, track-like, at least 60 pairs), and the **Peak at parent m/n**:
whether the mass spectrum shows the parent itself, undissociated. The line beside the button gives
the threshold. A candidate is a proposal, never an identification: several parents of nearly the
same m/n can explain one track ([method](#saxey-parent-outside)).

**Search tracks with an unranged fragment** lists *structures* B1, B2, …, lines on the map with
significantly more pairs than the control: their apparent parent m/n, the mass share μ of the
lighter fragment, the significance, the estimated pairs, the mirror test, the number of formulas
that explain them and the first one as a suggestion. Open a row for every formula, with whether
its ions are in the range file and the peak at its parent's m/n; **Count selected exactly** counts
one formula as the candidates are counted. The formulas are suggestions; nothing of this enters the
Multiplicity tile or the sums of the table above ([method](#saxey-unranged-fragment)).

Every table of the section can be copied as text ([Copying tables](#getting-started-copy-tables)).

<a id="saxey-significance"></a>

#### Interpretation of the significance display

The significance $\sigma = (O-E)/\sqrt{E \cdot (1+s)}$ ([The correlation-normalized histogram](#saxey-normalized)) states
by how many standard deviations the observed pair count $O$ deviates from the
number $E$ expected under the control group. Positive values accordingly mean
an excess of real pairs over random pairing, negative ones a deficit.

**It mixes effect size and statistical power.** The denominator grows only
with the square root of the counts, the numerator with the absolute deviation
itself: a bin with many pairs therefore reaches a high value even at a small
*relative* excess, whereas a sparsely occupied bin with the same relative
excess remains inconspicuous. High significance thus does not mean "strong
coupling" but "a deviation measured well enough, whatever its size" — the
same confusion as between p value and effect size in the co-evaporation
analysis ([Co-evaporation: reading the result](#coevaporation-reading)).

The significance display is thus suited for **finding** structure in mass
space in the first place — it is no measure of the **tendency of two species
to evaporate together**. For this question the co-evaporation analysis is
intended ([Co-evaporation: method details](#coevaporation-method)): for fixed species combinations it sets observed
against expected counts and, with the standardized residual $r_c$ ([The factor (1 − p) in the residual](#coevaporation-residual)),
supplies a standardized quantity normalized under the null hypothesis.

**Three kinds of pattern typically occur:**

- **Diagonal tracks** from the dissociation of molecular ions ([Dissociation: physics](#saxey-dissociation-physics)):
  a fragment whose apparent mass lies between the parent and the fragment
  mass produces, with its partner ion, a correlation along the curved decay
  track.
- **Negative significance at the crossing points of the same species with
  itself**, as a dead-time effect: two ions of (almost) the same mass have
  (almost) the same time of flight, and the detector preferentially loses one
  of two ions arriving close together in time ([Dead time](#dead-time)). This agrees with
  the finding on the **deficit of pure repetitions of the same species** in
  the co-evaporation analysis ([Co-evaporation: reading the result](#coevaporation-reading)) and with the direct finding in
  the dead-time histogram ([Dead-time analysis: direct evidence](#dead-time-evidence)) — three methodologically independent
  analyses, the same effect.
- **Horizontal or vertical lines at the masses of frequent species:** every
  correlation in which a frequent species takes part appears as a stripe at
  its fixed mass across the entire range of the partner mass — in contrast to
  the diagonal of a dissociation track or the point-like node of a specific
  species pairing.

<a id="saxey-method"></a>

### Method details

<a id="saxey-normalized"></a>

#### The correlation-normalized histogram

The same principle in mass space, with the same control as $g(r)$ ([Control groups](#controls)):
every multiple event receives a random partner event of the same
multiplicity within $W = 100$ multiple events, and for every real pair a
control pair is formed from a randomly chosen ion of the event and a randomly
chosen ion of the partner. This is done ten times (`CONTROL_MIXES`), and the
control histograms are summed. Events without a partner of their
multiplicity in the window drop out of **both** histograms; the view states
their number. They are few, and all of high multiplicity.

The same multiplicity is even more important here than for $g(r)$: the mass
spectrum of the double events differs from that of the larger events. The
earlier control, random ions from multiple events within 1000 events without
the same multiplicity, mixes these spectra and in the null test shows up to
about 10 σ where there is nothing ([Why random positions](#controls-random-positions), control A).

**Why random positions.** In mass space, too, the ions of an event are
sorted by time of flight, that is, by mass. A control with the fixed
positions $k/l$ of the real pair copies this sorting and produces spurious
signals exactly at the nodes of equal mass: in the null test
([Why random positions](#controls-random-positions)) it reaches about +100 σ
at the node of a species with itself (B), with only one random side about
−100 σ (C), and most pixels lie beyond 3 σ. With a random position on both
sides (D) all nodes lie within ±1 σ and no pixel beyond 3 σ. The same null
test with the code now in use (variance under the null hypothesis as below,
5 seeds) gives with ten mixes a mean within 0.1 of 0, a spread of 0.94 to
1.00 and no pixel beyond 3 σ.

**The quotient is the wrong measure here.** It weights relatively and is
dominated by low-statistics bins: a bin with 128 real against zero control
counts yields an enormous but meaningless value. The decay tracks, which are
spread over hundreds of bins and have only a moderate excess per bin, are
drowned out.

**The significance of the excess** solves this:

$$\sigma = \frac{O - E}{\sqrt{E \cdot (1 + s)}}, \qquad E = s \cdot K, \qquad
s = \frac{N_\text{real}}{N_\text{control}},$$

with $O$ the real histogram of the pairs used, $K$ the summed control
histogram and $s$ the ratio of the pair counts (about 0.1 for ten mixes).
The variance is the one under the null hypothesis that there is no
correlation: then $O$ is Poisson-distributed with mean $E$, and the control
contributes its own counting noise $s^2 K = s \cdot E$, together
$E + s \cdot E = E \cdot (1 + s)$.

Why $E$ and not the observed $O$: with $O + s^2 K$ the value depended on the
number of mixes. At a node far below its expectation (self node, see below)
$O$ is small, the variance then consisted almost only of the control term,
and ten mixes reduced it by the factor 10, so that such a node grew in
magnitude with the number of mixes, on the same data.
More mixes, however, are only meant to lower the control noise. With the
variance under the null hypothesis, $\sigma$ depends on the number of mixes
only through the factor $1 + s$: 2 for one mix, 1.1 for ten. This is the
actual control noise, and it changes the magnitudes by at most
$\sqrt{2/1.1} \approx 1.35$. A regression test
(`test_significance_does_not_scale_with_the_number_of_mixes`) checks this on
synthetic data with an excess node and a deficit node. The even earlier
formula $\sqrt{O + E}$ counted the control noise as if the control were not
larger than the real histogram, and gave a spread of about 0.7 instead of 1
in the null test.

**Lower bound for empty control bins.** A bin with real pairs but without
control pairs ($O \gt 0$, $K = 0$) would have the variance 0. In the variance
term, and only there, $K$ is therefore taken as at least 1; $E$ stays 0, and
the bin receives a finite, large value $O / \sqrt{s \cdot (1 + s)}$. Bins in
which both histograms are empty remain masked.

The significance weights with the square root of the counts, so that extended
structures with many counts prevail. In this display the decay tracks become
visible, while the bright nodes of the frequent species, which dominate the
raw histogram, fall back to zero.

**Negative significance at the nodes.** At the mass pairs of frequent species
the significance can be negative, so there are *fewer* real coincidences there
than with random pairing. The obvious explanation is the dead time:
two ions of almost equal mass have almost equal time of flight, and the
detector preferentially loses one of two ions arriving close together in
time. Real, correlated pairs arrive simultaneously more often than control
pairs and are therefore more strongly affected.

Check it in the dead-time histogram ([Dead-time analysis: direct evidence](#dead-time-evidence)),
which shows the loss directly. One and ten mixes differ by the factor
$\sqrt{(1 + 1)/(1 + 0.1)} \approx 1.35$ from the control noise. A node of two different species with an excess lies higher than
with the earlier formula: there $O$ is larger than $E$, and the variance now
contains $E$ instead of the larger $O$. Whether a deficit at the self nodes
comes entirely from the dead time or partly contains a real effect the
significance does not settle.

<a id="saxey-dissociation-physics"></a>

#### Dissociation: physics

The idea behind the decay tracks; what the program implements is in
[In-flight dissociation](#saxey-dissociation), which writes the same formula with $\alpha = 1 - f$.

If a molecular ion of mass $m_0$ and charge $n_0$ decays, once it has passed the
fraction $f$ of the potential drop between tip and detector, into a fragment
$(m_1, n_1)$, its apparent mass-to-charge ratio is

$$\left(\frac{m}{n}\right)_{\mathrm{app}}
= \frac{m_1}{\frac{m_1 n_0}{m_0}f + n_1(1-f)}.$$

At $f = 0$ this gives the true fragment mass $m_1/n_1$, at $f = 1$ the parent
ion mass $m_0/n_0$. In between runs the curved track that is visible in the
Saxey histogram. $f$ is a fraction of the potential, not of the path: in the
tip's field ($V \propto R/r$ for a tip of radius $R$) 90 % of the potential
has dropped ten tip radii from the tip, a few hundred nanometers. [In-flight dissociation](#saxey-dissociation) writes
$\alpha = 1 - f$, the fraction still ahead.

The planned detection procedure uses this formula directly: from the first
ion of a pair, $f$ is solved for, this $f$ is inserted into the formula for
the second fragment and compared with the measured value. Within a tolerance
the pair is a dissociation candidate. This is exact and vectorizable and
requires no sampling of the curve.

Limit of the procedure: fragments that decay very early practically reach
their true mass and cannot be distinguished from genuine co-evaporation.

<a id="saxey-dissociation"></a>

#### In-flight dissociation

A molecular ion that splits on its way to the detector gives two ions in one event that are
neither at their own m/n nor at the parent's: in the Saxey histogram they lie on a curve, the
decay track. The method, and the checks of it named below (an exact time-of-flight integration,
synthetic decays), come from a study of in-flight dissociation (study not yet published), which also applied it to
measured data; this section says what LIME takes from it.

<a id="saxey-track"></a>

##### The track

A parent of mass $M$ and charge $n$ splits into fragments $(m_a, q_a)$ and $(m_b, q_b)$,
$m_a + m_b = M$, $q_a + q_b = n$, when the fraction $\alpha$ of the tip potential $V_0$ is
still ahead of it ($\alpha = 1$ on the tip, $\alpha = 0$ after the full acceleration;
$\alpha = 1 - f$ of [Dissociation: physics](#saxey-dissociation-physics)). Up to the decay the parent gains $n e V_0 (1-\alpha)$, of which
fragment $i$ carries the mass fraction $m_i/M$; afterwards it gains $q_i e V_0 \alpha$ on its
own. With no kinetic energy released in the decay, and the acceleration short against the drift
(the flight time measures the final speed), fragment $i$ is recorded at

$$\left(\frac{m}{n}\right)_i = \frac{m_i}{\frac{m_i}{M}\, n\,(1-\alpha) + q_i\,\alpha}.$$

At $\alpha = 1$ that is $m_i/q_i$, its own peak: both fragments together sit on the **node**
of the two peaks. At $\alpha = 0$ it is $M/n$ for both: the **parent end** on the diagonal.
The usual approximation ([Saxey 2011](#ref-saxey-2011)); the study checked it against
an exact time-of-flight integration in a $V_0 R/r$ potential, acceleration included: relative
deviation $2 \cdot 10^{-7}$ for $R = 50$ nm and a flight path of 0.1 m near the tip
($\alpha = 0.95$), $1.6 \cdot 10^{-6}$ at $\alpha = 0.1$; for a tip of $R = 1$ mm $2 \cdot 10^{-3}$
to $9 \cdot 10^{-3}$ over the same range of $\alpha$ ([test_decay_tracks.py](../tests/test_decay_tracks.py) repeats that
check; the deviations away from the tip from the independent review of 2026-11-12). For the method
that is negligible ($10^{-6}$ is $6 \cdot 10^{-4}$ F). It holds for a straight flight path (LEAP
5000 XS, 4000 X Si), not with a reflectron.

**Assumption: no kinetic energy released.** The formula assumes the decay releases no kinetic
energy; the check above covers only the acceleration. A release $\varepsilon$ along the flight axis
is amplified, to first order $\Delta \ln(m/n) = \mp 2\sqrt{E_\text{before}\,\varepsilon_i}/E_\text{end}$,
one fragment shifted up, the other down. Computed exactly for a parent of about 600 Da, 2+ → 1+ + 1+,
at 5 kV (review 2026-11-12, shift in units of F):

| ε | α = 0.99 | α = 0.9 | α = 0.5 | α = 0.1 |
|---|---|---|---|---|
| 0.1 eV | ∓0.2 F | ∓0.7 F | −1.8 / +1.5 F | −2.6 / +1.8 F |
| 1 eV | ∓0.7 F | ∓2.3 F | −5.7 / +4.6 F | −8.3 / +5.8 F |
| 5 eV | −1.8 / +1.5 F | ∓5 F | −12.7 / +10.3 F | −18.5 / +13 F |

For a 2+ ion splitting into two 1+ fragments a Coulomb energy of a few eV is to be expected, and a
band of ±1 F would then be nearly empty along most of its length. The data show signal in the
band but do not decide the question: the isotopologue tracks lie 1-1.5 F apart, so a shifted pair
nearly always lies within 0.5 F of some neighboring track again. The channel sums ([Excess pairs per channel](#saxey-excess)) are
therefore largely robust against a release (by chance, through the comb of tracks), the
assignment of alpha per step and the acceptance per step are not. The sector ([The sector estimate](#saxey-sector)) is robust,
since the two fragments are shifted in opposite directions. Not measured: the cross profile of a
channel with few isotopologues would decide it.

**Reciprocal coordinates.** $1/(m/n)_i = (n/M)(1-\alpha) + (q_i/m_i)\,\alpha$ is linear in
$\alpha$: in $(1/x, 1/y)$ every track is a straight segment from the node
$(q_a/m_a, q_b/m_b)$ to the point $(n/M, n/M)$ on the diagonal, and $\alpha$ divides it
linearly -- the energy is shared linearly. The pair counting ([Excess pairs per channel](#saxey-excess)) uses this to discard
tracks out of reach cheaply.

<a id="saxey-channels"></a>

##### Channels from the range file

`lime_apt.analysis.decay_tracks.decay_channels`:

1. **Ions of the range file.** For every range the charges $n = 1 \dots 4$ at which an
   isotopologue of its species has its $M/n$ in the range -- the isotopologue test of
   `charge_states` ([Detection of the charge states and pairs](#field-detection)), and for a range that holds none, within the same tolerance of
   0.1 Da around it. A range can give more than one ion; one that gives none is reported, not
   guessed. The study took the charge as round(mean mass / range center) instead; that fails
   for a range a little off every isotope of its species (a range labeled Ga 0.05 Da above
   69Ga 2+, where no Ga isotope lies at any charge but 69Ga 2+ lies within the tolerance).
2. **Compositions are compared with their elements in alphabetical order.** Compared in the
   order a range file lists them, a species written `B3A3` in a file whose other species
   list A first would miss every one of its channels.
3. **Parents:** ions of charge 2+ or more with at least two atoms. **Mass conservation:** every
   split of the parent's atoms into two non-empty parts. **Charge conservation:** every split
   of $n$ into $q_a + q_b$, both $\geq 1$. A channel needs both fragments, with exactly these
   charges, among the ions of the range file.
4. **Not covered:** neutral fragments (only one ion of the pair is detected; a neutral that
   kept its speed from before the decay would arrive at $M/(n(1-\alpha))$, beyond the parent's
   m/n, and is not looked for), decays into three or more fragments, a fragment that is not
   in the range file.
5. **Isotopes.** One track per combination of the fragments' isotopologues: each fragment's
   isotopologues of at least 1 % of its most abundant one, merged when closer than 0.05 Da;
   combinations of at least 2 % of the most abundant one (the study's values; a range file
   of a compound of two heavy elements with many isotopes gives over a thousand tracks for
   a few dozen channels). The masses are NIST's (`io/isotopes.py`); they differ
   from the study's table by less than $10^{-5}$ Da.
6. **Degenerate channels:** a fragment within $2 \cdot 10^{-3}$ (relative) of the parent's
   $M/n$ -- e.g. AB²⁺ → A⁺ + B⁺ with two fragments of nearly equal mass -- has a track of no length. Listed, not drawn, not
   counted.

The channels are numbered from 1 by the parent's m/n, as in the study, so the numbers of its
tables carry over. A range file of a compound with many molecular ions gives a few dozen
channels; one of atomic ions and few molecular ions may give none.

**Display** (Saxey view, "Show decay tracks"): one curve per channel from the fragments'
mean masses, only above the diagonal (fragment of lower m/q on x), so the lower triangle of the
symmetric histogram stays uncovered; a color per parent ion and the channel number near the
node (the colors are the Okabe-Ito palette, [Okabe & Ito 2008](#ref-okabe-2008); [Wong 2011](#ref-wong-2011), so that they stay
distinguishable with color vision deficiencies), less every color within
CIEDE2000 ([Sharma et al. 2005](#ref-sharma-2005)) 20 of a color of the scale on display or of
the plot background, so they change with the scale; with more parents than colors they come back
with dash-dot, dotted and dash-dot-dot lines; every curve has a rim beneath it (0.7 px on each side) and every number a halo, black on a
light ground and white on a dark one, the ground being the scale's center for the significance and
the background for the raw histogram; the parent's row in "Decay channels" shows the same color); the decay equation as tooltip; single channels can be hidden. Until "Decay
channels" has counted them ([Excess pairs per channel](#saxey-excess)) the channels are only possible ones and every curve is drawn
thin (0.8 instead of 1.6 px) in its parent's color as at 60 % opacity on the map's ground (the
rim stays beneath the line, 0.7 px on each side; widths in logical pixels); a count then shows only the channels with signal (track-like, concentrated or
borderline in the doubles), in their colors, unless a mark was set by hand since the dataset was
set. The numbers are
placed in screen pixels: each tries nine spots along its track (alpha 0.93 down to 0.15), on
either side of the curve, and is left out if every one would cover a number placed before; the
selected channel goes first, then a candidate's number shown, then the channels with signal by
their rating, then the rest; they are placed again on every zoom and at the size of an export. Candidate tracks ([Tracks whose parent is not in the range file](#saxey-parent-outside)) are drawn dashed;
their numbers only for the one hovered or selected in the list. The channels
follow the species selection (`effective_ranges`). The curves are part of the image and the
data export; the histogram itself does not change.

<a id="saxey-excess"></a>

##### Excess pairs per channel

`lime_apt.analysis.dissociation.decay_channel_excess` (Saxey view, section "Decay channels";
reference `lime_apt.reference.dissociation.channel_excess`), the method of the study (study not yet published):

- **Pairs and control:** the pairs of the double events and, separately, of the triple events,
  each against its own event-mixing control (window 100, 10 mixes, seed 0, the stream of
  `EventMixingControl` per multiplicity -- not the one of the significance map, which draws over
  all pairs). Expected = scale x control, scale = real pairs / control pairs.
- **Geometry** in ln(m/n), in units of the relative peak width F = FWHM/m. Each pair is compared,
  both ways round, with every isotopologue track of every channel and goes to the nearest:
  **node** (within 3 F of the crossing of the fragments' peaks), else **parent end** (within 3 F
  of (M/n, M/n)), else the **band** within 1 F of the track, or the **side bands** at 1.5-2.5 F.
  The distance to a track is that of the nearest of three candidate points (the alpha at which
  fragment a lands on the pair's x, the one at which fragment b lands on its y, and the foot
  point between them), as in the study.
- **Corrections on the band.** Event mixing keeps every species' marginal distribution, so an
  excess at a node forces a deficit along its peak lines, which on the band can reach large
  negative significances. Pairs with an ion within 1 F of any range of the file are left out (the veto;
  all ranges, also of deselected species, whose peaks are there all the same). The track between
  the node and parent-end circles is cut into 12 steps in alpha; each step's excess is divided by
  its acceptance, the abundance-weighted share of the isotopologue tracks' center lines outside
  the veto; steps below 0.5 are left out. The side bands' excess is subtracted. The **naive
  band** is the band's excess without veto and side bands.
- **Errors over events:** a control pair counts with its real pair's own event. The events are
  dealt into at most 2^14 groups (event number modulo G; one group per event if there are
  fewer), the excess is summed per group, var = G/(G-1) Σ (S_g - S̄)², the convention of [Errors of the PME, the counts and the corrected PME](#multiplicity-errors).
  Interleaved, not contiguous groups: the PME drifts over an acquisition, and contiguous groups
  count that drift as noise (they give a larger error than one group per event; interleaved
  groups do not). The study summed (r_e - s c_e)² over events
  without subtracting the mean; the errors differ by less than 0.3 %.
- **Rating** after the study's criteria: track-like at ≥ 5σ and still ≥ 3σ without its largest
  step (`rate`; the error without that step is the other steps' errors added in quadrature, the
  covariance between steps through shared events neglected); concentrated at ≥ 5σ otherwise;
  borderline at 3-5σ. On the study's data this gives its hand-made rating exactly. A rule "no step
  above 50 % of the positive sum" does not: a channel spread along its track can have just over
  half of its excess in one step.
- **Speed.** The study tested every pair against every bounding box it lies in. Here a grid of
  F x F cells lists, per cell, the nodes and parent ends within reach and the tracks that come
  within reach (sampled at F/2, reach widened by the sampling and the cell), and a track candidate
  is first tested in reciprocal coordinates, where it is a segment ([The track](#saxey-track)): from
  |1 - e^{-t}| ≤ |t| e^{|t|}, a pair whose scaled distance there exceeds R e^R cannot lie within R
  in log space. A vetoed pair counts only in the naive band and is tested out to 1 F. Every label
  is the study's: on its cached pairs node, parent end, track distance, channel and alpha agree bit
  for bit wherever they decide a label. With the study's isotope table every track sum equals the
  study's to 10⁻¹³ (summation order); with NIST's masses (which differ by < 10⁻⁵ Da) a handful of
  pairs in a million change their label.
- **Peak width.** F is estimated from the data: median of the half-maximum widths (study method:
  bins of 0.002 Da, 5 bins smoothing) of the single-isotope ranges of atomic ions with at least
  1000 ions and without an isobar or another ion of the range file in the range (a 2+ dimer alone
  does not exclude it: it lies on every 1+ isotope). The window is 1.5 times the range's half
  width (at least 0.15 Da); a peak whose smoothed histogram does not fall to half its maximum on
  both sides inside it is left out, its width would be the window's (the smoothing only counts
  where all five bins lie in the window: zero padding at the edges once let such peaks through).
  The view lists the peaks used and the ones left out, with why. FWHM/m can differ between
  species and charge states, so LIME takes a single median and shows its spread. Over that spread
  the channel sums can change by more than their statistical error: check the peaks used and how
  far their widths scatter.
- **Specific in the sum, not per channel.** In a dense isotope pattern (a compound of two heavy
  elements with many isotopes) the isotopologue tracks of neighboring channels lie closer than the
  band, and no side band takes anything off inside the comb; each pair goes to the nearest track. A
  follow-up study of 2026-11-12 (study not yet published) checked this by putting synthetic decays into permuted pairs
  of such a pattern and counting them as LIME does, and by counting the sector with the track
  families shifted (both fragment masses × (1 + s)): the sum over the channels follows what was put
  in, the split over single channels does not, because part of a channel's excess is counted on its
  neighbors; and on a dense map "x % of the sector lies on documented tracks" is a statement about
  an area. The table "Decay channels" says so in its explanation and in the tooltips of "Doubles"
  and "Triples".

<a id="saxey-sector"></a>

##### The sector estimate

Called "sector bound" until the independent review of 2026-11-12. It is a bound in neither
direction: decays at the nodes, fragments that are not ranged and fragments outside the span are
missing from it, while pairs delayed together, pairs with an ion on a peak that is not ranged and
any clustering of ions off the peaks are counted in it (below).

`lime_apt.analysis.dissociation.off_peak_excess` (reference
`lime_apt.reference.dissociation.sector_excess`). The method is that of a second study of
in-flight dissociation (study not yet published); what it was checked on, and with what result, is under "Checked on
synthetic data" below.

**Why a sector.** For a two-body decay without energy release each fragment runs monotonically
from its own peak m_i/q_i (decay at the tip) to the parent's m/n (decay after the full
acceleration), and the parent's m/n = (m_a + m_b)/(q_a + q_b) is a weighted mean of the two
fragment peaks, so it lies between them. Hence the fragment with the lower peak appears heavier,
the other lighter, and both lie between the two fragment peaks: with both fragments ranged, inside
the span of the peak lines of the range file. Correlated delayed evaporation (a shared delay or
energy deficit) moves mostly both ions up instead. Counting all excess off the peaks, without a
model of the tracks, takes these for decays: a measurement of an alloy without any molecular ion gave an excess of a few thousand pairs
in its doubles.

**Ion classes.** Every ion gets one class from its ln(m/n) alone (`IonClassifier`), F the relative
peak width:

- *vetoed*: within 1 F of a range (the peak-line exclusion, all ranges of the file);
- otherwise its *direction* from the nearest peak line in ln(m/n) -- the isotopologue lines
  (≥ 5 % of the largest) of every ranged ion inside its own ranges (`peak_positions`) -- "up" above
  it, "down" below; the pair is thereby seen from the crossing of the two peak lines nearest to
  its ions;
- its *zone*: "near" within 3 F of a range, else "far";
- *low* and *high*: below the lowest or above the highest peak line. No peak crossing brackets
  such an ion, so "lighter than the nearest peak" is no measurement there.

**Regions.** A pair's label is (class of its lighter ion, class of its heavier ion), and every
region is a set of labels (`PAIR_REGIONS`). *Off the peaks*: neither ion
vetoed, not both near. It splits without overlap into the **sector** S (both ions inside the span,
one up and one down), "outside span" (one up, one down, but an ion low or high), "both up" and
"both down". S is counted; the rest is shown, not counted. S itself is "toward" (the lighter ion
up, the heavier down: a track leaving its own node) plus "apart" (the other way round: the late
end of a track whose parent lies on or beside a peak line, and any track with a foreign peak line
between its ions); in a dense spectrum "apart" can carry more than half of S, so both count.

The span rule follows from the kinematics above and is what keeps S small for an alloy without
molecular ions: there, most pairs with an ion below the span have a light ion at 1.2-1.4 Da and
the heavy one in the tail above a peak -- a pair late together, H⁺ with a metal ion, that looked
"one up, one down" only because hydrogen is not ranged. What S no longer holds: decays with a
fragment that is not ranged or lies outside the span. Such a measurement is evidence for the span
rule, not for the direction rule: a spectrum of only a few peak lines keeps pairs delayed together
out of S at any delay (see "Correlated pairs that are not decays" below), so a small S follows from
its geometry, not from the direction separating decays from other correlated pairs.

**Counting.** Real and control pairs are walked in blocks (`EventMixingControl`, window 100, 10
mixes, which pairs an event with another of the same multiplicity) and counted as integers per
(event group, multiplicity class, label): groups are the event number modulo 4096 ([Errors of the PME, the counts and the corrected PME](#multiplicity-errors)),
multiplicity classes 2 ... 12 and "above 12". Doubles and triples each go through a control of
their own, all larger events through one together, each with seed 0 (the study's streams). The
excess is real minus control per mix, its error over the groups. Integers added in block order:
the result does not depend on the number of threads. Events without a partner of their
multiplicity inside the window contribute neither real nor control pairs.

**Acceptance** (`random_track_acceptance`). The share of a decay track that lies in S, as the mean
over random two-body tracks in the dataset's own peak pattern: 3000 draws, charges 1-2, fragment
m/q log-uniform in the mass range and then moved to the nearest peak line (a direction is taken
from peak crossings, so a track must start at one; nearly degenerate pairs are skipped), alpha
0.05-0.95 in 200 points, seed 29. Mass range: the channels' fragments and the molecular ions made
of the channels' elements; without channels the whole range file. The acceptance depends strongly
on the peak pattern (from about a quarter in a dense pattern to three quarters in a sparse one;
the Monte Carlo spread over seeds is below 0.01, negligible). **The acceptance is the largest
systematic uncertainty of the estimate, and it is not in its ± (which is statistical only).** Two
assumptions enter:

- *The transfer from random tracks to the channels that are there.* The assigned channels' own
  acceptance in S can be about 20 % above that of the random tracks, which run over more foreign
  peak lines and are seen "from the wrong line" more often (an eighth of their points each count
  as both up and both down).
- *Alpha spread evenly between 0.05 and 0.95.* A model assumption. A_S falls towards the parent end,
  so another weighting changes it.

The review of 2026-11-12 (study not yet published) compared four assumptions for the weighting: random tracks with
alpha spread evenly (the program), the assigned channels' own tracks, a constant decay rate in time
(weight 1/(α²√(1−α))) and decays near the tip (exp(−(1−α)/0.1)). The choice moves A_S, and with it the
PME′ ([The PME without in-flight dissociation](#multiplicity-dissociation)), by a systematic amount
that the statistical error does not contain. **A check from the data themselves:** random tracks
predict the ratios "both down"/S and "both up"/S; with the observed share of S in the excess off the
peaks and the random tracks' acceptance off the peaks, A_S can be estimated from the data. It is a
consistency check, not a measurement of the acceptance. Which way the estimate
errs as a whole is not known ([The PME without in-flight dissociation](#multiplicity-dissociation)).
The 10 % quantile of the single tracks, which the first version showed as "conservative", is not
used: for a sum over many tracks the quantile of one track is no sensible unfavorable case (in a
dense pattern it multiplied every excess pair by more than ten).

**What the control takes back** (`solve_decays`; reference `decays_from_excess`). The control
keeps every ion's own mass, so the fragments of a decay also appear in control pairs. With N
events of m ions, D decays among them, φ = 2D/(mN) the share of fragments among their ions, f the
class shares of a fragment (from the same random tracks), s those of the other ions (measured:
pool = (1 − φ) s + φ f) and B(p, q) the probability that an ion from p and one from q form a pair
in S, the sector excess is E = D·g(D) with

$$g = A_S - 2(1-\varphi)B(f,s) - \varphi B(f,f) + (1-\varphi)B(s,s) - (1-\kappa)(m-2)\varphi\,[B(f,f) - 2B(f,s) + B(s,s)].$$

κ says how much more often than at chance an event with a decay holds a second one: 1 for decays
independent of each other, 0 if two never share an event. For doubles and triples κ = 0 holds
strictly (a second decay has no room), from four ions on κ = 1 is used. D·g(D) rises and falls
again -- a class that consists of decayed events has its fragments in the control as well, and
the excess vanishes --, so the smaller root is taken; the **saturation** E / max D·g(D) says how
close a class is to that limit (near 1 its decays are no longer determined, above 1 there is no
solution). The take-back per decay depends on the dataset; it was also checked by putting
synthetic decays into measured events (study not yet published).

**Where `solve_decays` departs from the formula** (and from the reference `decays_from_excess`,
which has neither step): φ is limited to 0.999, and s is computed as pool − φ f with every class
share cut at 0 and then normalized again, instead of (pool − φ f)/(1 − φ). The two agree as long
as no class is rarer in the pool than φ f asks for; where one is, the fast version and the
reference compute different gains. Whether that limit is reached on measured data has not been
checked.

**Checked on synthetic data** (the study's five scenes, [test_sector_bound.py](../tests/test_sector_bound.py)): one decay
per event in events of 2 to 5 ions is found within the error (without the take-back 12-20 % are
missing); no decays give zero; pairs late together are not counted; several decays per event at
chance rate give the PME to 0.12 percentage points; two decays always together are counted about
twice (factor 1.8-1.9, upward). A class whose events all hold a decay (6 ions in those scenes)
is not determined.

**Not in it:** decays at the tip (both fragments in the node zone; alpha above 0.95; with a short
lifetime most decays, indistinguishable there from co-evaporation), decays under peak lines beyond
what the acceptance covers, and fragments outside the span.

**Counted although not decays: peaks that are not ranged.** Their lines are missing as reference
and as veto, so their pairs are *counted*, not lost: pairs that a range would have vetoed land in
the regions off the peaks. A range file that leaves a few percent of the ions in narrow unranged
peaks can put about a tenth of the sector excess on them.

**Correlated pairs that are not decays.** The direction separates decays from other correlated
pairs only in a sparse spectrum. In a dense one it hardly does (review 2026-11-12):

1. *Two ions off the peaks in the same event, direction at random* (no decay): such a pair lands
   in S almost as often as a decay. The sector tells "decay" from "two ions off the peaks occur
   together" only by that difference.
2. *Pairs delayed together*: real doubles with both ions on a peak line, both delayed by the same
   flight time (an ion delayed more than halfway to the next line counts as lighter). Their share
   in S relative to "both up" grows with the delay (in a dense pattern from about a quarter at a
   mean delay of 3 % in Δm/m to above one at 30 %); in a sparse one S stays empty at any delay. On
   measured data of a dense pattern the observed ratios can lie inside the delay model's range;
   then the sector excess can be reproduced without a single decay.

Where such pairs make up the sector excess, the value is not a number of decays but of the
antidiagonal correlated excess; the tile's tooltip says so.

**Diagnoses of the follow-up study (2026-11-12)** (study not yet published; not in the program). They refine the
review's estimates above:

- *Delay, measured.* Pairs "both up" have a reference node; per delay bin the excess over the
  difference of the two ions' delays is fitted with a template of pairs delayed together (simulated
  from the real pairs on peak lines, shift in flight time, i.e. √(m/n)) and a broad one, and the
  same delays are put through the regions, which predicts the share of the sector excess that
  comes from delay. On synthetic scenes the fit finds 83-100 % of the delayed pairs in "both up"
  but predicts the sector up to 30 % too low for long delays, so these shares are a lower estimate.
- *Decomposition into decays, delay and clusters* (all five regions fitted together): on synthetic
  data it finds the truth; on measured data its result depends on the decay signature assumed
  (random tracks or the assigned channels). A diagnosis, not a number for the tile.
- *Acceptance span from the track geometry.* The random tracks weighted with the α-profile of the
  documented channels; the span of A_S comes from the geometry (the documented channels' own tracks)
  and translates to first order into a systematic of the PME′, which replaces the review's estimate
  as the systematic of the sector value.
- *Peaks without a range as a further veto*: tried, not in the program; it blocks a large share of
  the ions beside the peaks.

<a id="saxey-parent-outside"></a>

##### Tracks whose parent is not in the range file

`lime_apt.analysis.dissociation.candidate_track_search` (Saxey view, "Decay channels", button
"Search tracks with a parent not in the range file"), stage A of the plan for part 2:

- **Candidates.** Two fragments that are both ions of the range file fix their parent by mass and
  charge conservation, (A + B)^(q_A + q_B)+: there is no free parameter and nothing to fit. Every pair
  of ions of the range file (an ion with itself included) whose parent is not an ion of the range
  file, up to charge 3+, not degenerate (`candidate_channels`; a range file of a binary compound
  with many molecular ions gives one to two hundred).
- **Counting** as in [Excess pairs per channel](#saxey-excess), on the doubles, with the known channels competing for every pair.
- **Threshold from null samples.** The same is counted in three pseudo-real samples: one control
  mix as the real pairs, the other nine as their control -- nothing correlated is in them, but
  every candidate's noise is, so the largest null significance over all candidates carries the
  look-elsewhere effect. A candidate is found if its track excess reaches max(5σ, largest null
  significance + 1σ), is rated track-like, and holds at least 60 pairs (three times the method's
  floor of about 20 per channel seen on a dataset without molecular ions). All three samples come
  out of the same pass. Three samples do not measure the look-elsewhere effect: with 220
  candidates × 3 samples the largest of 660 normal values is about 3.2, so "largest null
  significance + 1σ" stays below 5 and practically never decides. The threshold is in effect 5σ
  local, plus the side-band subtraction and the 60 pairs. The null samples also hold no correlated
  pairs that are not decays ([The sector estimate](#saxey-sector)), so they say nothing about those.
- **Two passes for speed.** All candidates are first screened with their dominant isotopologue
  tracks (≥ 25 % of the most abundant combination; the null samples of this pass are over every
  candidate), then every one at ≥ 3σ is counted exactly with all tracks, however many (counting
  only the 15 best, as up to 0.18.0, left out real channels). The excess shown is that of the
  exact pass, with only these and the known channels competing, so it is somewhat larger than with
  all candidates competing. The exact pass keeps two integers per (label, event group), so its
  memory grows with the number of candidates passed on, not with the dataset (a hundred
  candidates counted exactly can need many gigabytes).
- **What a candidate is.** Several candidates can have parents of nearly the same m/n and be
  readings of one and the same structure, and the strongest can lie next to a known parent. A
  candidate is a proposal, never an identification. Synthetic: a channel whose parent was taken
  out of the range file is found with the excess it has as a known channel; without decays nothing
  is found.
- **Peak at the parent's m/n** (`parent_peaks`): does the mass spectrum show the parent itself,
  undissociated? Ions in a window from 1 FWHM below its lowest to 1 FWHM above its highest
  isotopologue line (≥ 10 % of the most abundant, at its charge) against two side bands 1 FWHM
  beyond it, together as wide as the window; excess ± Poisson error. A window overlapping a range
  of the file is not evaluable -- its ions would be counted -- and shows no number ("on a range, not
  evaluable"; the number is in the tooltip). Flagged: a side band on a range (the background is
  then too high), and an uneven background (the side
  bands differ by more than 3σ: a peak in one of them; a linear slope cancels). A peak supports the
  candidate, its absence does not rule it out (a parent that always splits leaves none), and the
  m/n may belong to another ion: check the isotope pattern of the peak (a contamination with an
  element of two isotopes of equal abundance shows two peaks of equal height 2 Da apart where the
  parent would show its own pattern).
- **Mirror test** (`mirror_test`, column "Mirror test"): the excess pairs within 1 F of
  the exact track (its most abundant isotopologue combination) against those within 1 F of the track
  mirrored across the straight line in ln(m/n) between node and parent end -- the same distance from
  that line on the other side, the opposite curvature --, only the parts of the two curves more than
  2 F apart and more than 3 F from both ends, only pairs of doubles in the sector ([The sector estimate](#saxey-sector)), each
  candidate on its own, against the event-mixing control; the difference with its error over events
  (4096 event groups, the differences per group). The method and its numbers are those of a
  script of the study (study not yet published): LIME reproduces its mirror test at every one of its nodes exactly
  (a test on measured data, not published with the program). Synthetic: 1500 decays give 33-34σ, without decays
  |z| ≤ 1.6. A hint, not a criterion: on a dense map the mirror band often lies on other tracks (a
  known channel can have fewer pairs on its track than on its mirror image), so a real track can
  have a small or negative difference.
- **Display**: after a search the candidates found and rated track-like are drawn,
  the others are listed with their mark off; the list sorts by any column, at first by
  significance, and rows without signal (below borderline) are gray.
- **Tracks of which a fragment is not ranged** are the subject of stage B, [Tracks with an unranged fragment](#saxey-unranged-fragment).

<a id="saxey-unranged-fragment"></a>

##### Tracks with an unranged fragment

`lime_apt.analysis.unranged_tracks` (Saxey view, "Decay channels", button "Search tracks with an
unranged fragment (slow)"). Stage A ([Tracks whose parent is not in the range file](#saxey-parent-outside)) needs both fragments in the range file.
Stage B looks for the other tracks without a list of channels to start from. It computes what a
study of stage B (report of 2026-11-11, study not yet published) computed, and reproduces every one of its stored
numbers (under "Validation" below); the parameters are the study's and are
constants of the module. **Search and display only:** nothing of it enters the
tile "PME without in-flight dissociation" or the sums of "Decay channels".

- **Geometry.** With a pair folded onto x ≤ y and (u, v) = (1/x, 1/y), a track is the straight
  segment from the node (q_a/m_a, q_b/m_b) to the parent end (p, p), p = n/M ([The track](#saxey-track)). Its slope is
  −m_a/m_b whatever the charges, so every point of it satisfies p = μu + (1 − μ)v with
  μ = m_a/M, the mass share of the fragment of lower m/q. A line is fixed by (p, μ); the charges
  only fix where the node lies on it, at R = (u − v)/p = R_node.
- **Pair maps** (`pair_maps`). The pairs of double events with neither ion within 1 F of a range,
  in cells of F/4 in ln(m/n) over an m/n range: the real pairs, the event-mixing control of stage A
  (window 100, 10 mixes, seed 0) and 40 further mixes, each used as a *null sample* -- a pseudo-real
  sample with nothing correlated in it. Counted block-wise into sparse maps (cell number, count);
  the counts are whole numbers, so the maps do not depend on the number of threads or the block
  size.
- **Mask** (`cell_mask`). Peak lines of the ranges (1 F) and of the peaks no range covers
  (`unranged_peaks`: the doubles' ion spectrum against its running median, ≥ 6σ, ≥ 1.3 times the
  background and ≥ 10 ions above it; their extent widened by 1 F), node zones (both ions within 3 F
  of a peak line), a band of 3 F at the diagonal (all lines of one p meet there), and the tracks
  already known: the range file's channels and those stage A found, 2.5 F around every
  isotopologue track and 3 F around nodes and parent ends. Stage A is therefore a precondition:
  the app takes its result for the dataset and FWHM/m from the result store, waits for the search
  if it is running, or runs it first.
- **Votes** (`Hough`). Every cell is projected for every μ (steps of F/6: at the largest R, 3, a
  step moves the line by at most half a p bin; cells that never reach a large R use coarser steps)
  onto ln p (bins of F/2) and the segment of R it lies in (edges 0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6,
  3). The field is kept in float32, summed over the segments up to each one, one field at a time
  per sample. Its entries are whole numbers far below 2²⁴, so every sum is exact and the result is
  bit-identical for any number of threads.
- **Channels, not lines** (`enumerate_channels`, `channel_lines`, `channel_stats`). Searched is
  every two-body channel of the chosen elements (parent 2+ or 3+, 2 to 10 atoms) with at least one
  fragment that is not an ion of the range file. The isotopologue tracks of a channel are lines
  (p_k, μ_k) with abundances w_k; those of one p bin are merged (weights added, p and μ averaged):
  combinations of the same total mass have the same p and a μ a few per mil apart, and as separate
  lines they count the same pairs several times (in the study that raised the null maxima of an
  isotope-rich case without decays from 3.4 ± 0.6 to 6.2 ± 1.3). Each line is read over a window
  of 1 F in ln p up to the segment of its node: R_k real and C_k control pairs. The channel's
  significance is the Li-Ma significance ([Li & Ma 1983](#ref-li-1983), eq. 17) of the effective counts
  R_eff = Σw_kR_k · Σw_k/Σw_k², C_eff alike, with the exposure ratio s = 1/10; the pairs on the
  channel are estimated as N = Σw_k(R_k − sC_k)/Σw_k². Rated: at least 20 estimated pairs, at
  least 0.1 expected, at least half of the abundance on lines with μ in [0.05, 0.95] (lines
  outside run along peak tails).
- **Threshold.** The largest channel significance of each null sample (without the minimum of
  pairs) is the distribution of the maximum under "nothing correlated", with the look-elsewhere
  effect of all channels in it. The threshold is the largest of 5σ, the largest of the 40 null
  maxima, and the 1 % quantile of a Gumbel distribution fitted to them by its moments.
- **Hits, one after the other** (`search_maps`). The strongest channel above the threshold is a
  hit; the cells on its lines are taken out of the real and the control map (the transform is
  linear, so their field is subtracted), and the statistic is computed again. The channels that
  fall below the threshold with it explained the same pairs: they are the hit's other formulas.
- **A hit is a structure, its formulas are suggestions.** In a dense isotope pattern the count per
  channel is not specific: channels of nearly the same apparent parent m/n and mass share take the
  same pairs (follow-up study of 2026-11-12, [Excess pairs per channel](#saxey-excess)). An exact count confirms a structure, not a formula. The
  user interface therefore lists structures (B1, B2, ...) with their *apparent* parent m/n (1/p),
  μ, significance, estimated pairs and number of formulas, shows the first formula as a suggestion
  and all of them in the tooltip and in rows to open -- per formula whether its parent and
  fragments are ions of the range file and the mass spectrum at the parent's m/n (`parent_peaks`,
  [Tracks whose parent is not in the range file](#saxey-parent-outside)) --, and never calls a formula assigned or identified. The tracks are drawn dashed from
  the first formula.
- **Mirror test.** Each structure's first formula gets the mirror test of [Tracks whose parent is not in the range file](#saxey-parent-outside)
  (`dissociation.mirror_test`, `with_mirror_tests`), the same as in stage A's list: a hint, not a
  criterion. The study's own mirror test on the pair maps (cells, Poisson errors) is not used, so
  the two lists show the same quantity; the numbers differ from those in the study's report.
- **Exact count on request.** The count of [Excess pairs per channel](#saxey-excess) with side bands for one formula at a time
  (`candidate_track_search` with this channel as the only candidate), against the known channels
  and the tracks stage A found; the result is shown in the row. The study counted the first
  formulas and up to three alternatives of all hits together, competing for every pair; counted
  alone a formula has no such competition and can come out larger.
- **Elements and m/n range.** The formulas are built from the elements checked: at first those
  that make up at least 1 % of the ranged atoms (`ranged_atom_shares`, `default_elements`: every
  ion in a range of the range file adds the atoms of its species, ions on overlapping ranges of two
  species left out); the other elements of the range file are listed unchecked, with the reason in
  their tooltip -- a trace element adds ambiguity (Ti₂O₂ ≈ Te) and channels. Each further element
  multiplies the number of channels (two elements: about 1100; four: about 60 000) and with it the
  run time. The m/n range of the pair map is set in the section; its default is read from each
  dataset (`doubles_mass_range`): from the 0.1 % to the 99.9 % quantile of the m/n of the ions of
  double events, rounded outward to 0.1 Da, the upper bound at least 1000 Da (`MIN_UPPER`: a decay
  of a heavy parent has a fragment beyond the 99.9 % quantile by its nature; the map starts at the
  lower bound and ends at the cell edge at or above the upper one, so both are edges of the grid).
  Both defaults are read once per dataset in a worker when the Saxey view is shown, the fields held
  meanwhile; a new species selection checks the default elements again and keeps the m/n range.
- **The m/n range fixes the grid**, so the threshold and the significances depend on it. A wider
  range has more cells per axis and so more lines for the null samples to reach a maximum on, so
  the threshold depends on the grid; LIME derives it from null maps of the same grid (the largest
  of 40 null maxima and their Gumbel quantile), and structures close to it can come and go with the
  range. With another grid another reading of the same structure can move to the top, which shows
  directly what "the formulas are suggestions" means. The range comes from the doubles' quantiles,
  not a fixed 0.9–1000 Da; a quantile can cut off a fragment of a heavy parent
  beyond the 99.9 % quantile, hence the upper bound of at least 1000 Da. The study set the range per
  dataset by hand.
- **Validation.** Against the study's stored results (a test on measured data, not published with the program): with the study's m/n ranges and elements every number is reproduced
  -- hits, thresholds, first formulas, their alternatives, significances and pairs as stored.
  Synthetic (the study's generator, [synthetic_unranged.py](../tests/synthetic_unranged.py)): a channel with an unranged
  fragment is found from 200 decays in 200 000 events with its parent's m/n within ± 0.5 FWHM;
  without decays nothing is found; two crossing tracks are both found; an isotope-rich channel
  (every atom's isotope drawn) is one hit; one thread and the default give the same numbers bit
  for bit.
- **Run time and memory.** On a large, dense dataset the search takes long, most of it stage A,
  and needs much memory; on small datasets a minute or two. Peak memory is set by the pair maps'
  passes over the control, not by the fields. An exact count of one formula afterwards takes
  seconds to minutes.
- **One computation, whoever asks** (`app/_shared_computations.py`). The count of "Decay channels"
  (asked for by the multiplicity view's tile and by the Saxey view), stage A and stage B run at
  most once at a time per dataset and settings: a second requester waits for the result of the
  computation running and says where it runs; cancelling in one place stops it only if no other
  place waits for it.
- **Limits.** The estimated pairs are those in the lines' windows of the masked map, not a
  corrected number of decays. A track that lies under the mask (near a known track, a peak line or
  the diagonal) is not found. Decays into three fragments and decays of which a fragment is
  neutral leave no such line. The observed multiplicity is the binomially thinned true one: the
  numbers of pairs are not comparable between instruments of different detection efficiency.

<a id="saxey-export"></a>

### Export

- **Export plot…** (the button in the map's top right corner, or right click on the map): the map
  with its color bar as PNG, SVG or PDF, the plot area square as on screen; in SVG and PDF the image
  is embedded as a lossless raster, axes, tracks and numbers stay vectors
  ([Exporting plots](#getting-started-export)). The file records the mode, the mass range, the bin
  width, whether ranges and decay tracks are shown and the numbers of the channels drawn, that all
  pairs of ions within each event are used, the color scale with its range and how it was set, and
  in *Significance* the control (event mixing, window 100 multiple events, 10 mixes, seed 0).
- **Export data…** (same menus): the map as CSV, one row per bin (`x_low`, `x_high`, `y_low`,
  `y_high`, `value`), every bin of the mass range: a million rows at the defaults. In *Raw counts*
  the value is the pair count, also where the color scale is logarithmic; a bin without a pair is 0,
  and the sum over the map is twice the number of pairs, since the map is symmetric. In
  *Significance* the value is in σ, and a bin where both histograms are empty is an empty field.
  With decay tracks drawn, the file is in long format: the map is the series `Saxey histogram`, every
  drawn track a series of its own (`decay track #1 CoNb 2+ -> Co+ + Nb+`) with the points of its
  curve in the columns `x`, `y` (Da) ([Exporting the data](#export-data)).
- **The bar chart of Decay channels** has its own export button. **Export data…** writes one row per
  channel and multiplicity (series `doubles (pairs of events of 2 ions)`, `triples (…)`): `x` the
  channel number, `y` the corrected track excess in pairs, and the columns `channel` (its decay),
  `track error [pairs]`, `steps used`, `band [pairs]`, `band error [pairs]`, `node [pairs]`,
  `node error [pairs]`, `parent end [pairs]`, `parent end error [pairs]` and `rating`, every column of
  the table. The parameters record FWHM/m and
  where it came from (with the peaks of the estimate and their widths), the band, side bands,
  node and parent-end radii and the veto in units of FWHM, the multiplicities, the control (window,
  mixes, seed) and that the errors are over events.
- The tables of the section have no export of their own; they are copied as text
  ([Copying tables](#getting-started-copy-tables)).

<a id="correlations"></a>

## 8. Correlations

<a id="correlations-what"></a>

### What it shows

Any two quantities of the ions against each other. In the mode **2D histogram** the tab counts every
ion at (x, y) of two quantities chosen from a list and draws the counts as an image on a logarithmic
color scale, with a color bar. In the mode **PME profile** it shows instead the PME, the fraction of
ions in multiple events, per bin of one quantity, with its error over events.

The quantities: the reconstruction coordinates x, y, z (nm), the detector coordinates and the
detector radius (mm), the multiplicity, the pulses since the previous event, the standing voltage
(V), the m/n (Da) and the time of flight (ns). It is the general case of the tabs with a fixed pair:
m/n against m/n (Saxey), distance against ToF difference (Dead time). The most common use of the
PME profile is to plot the PME against a quantity that follows the course of the measurement, such
as the standing voltage, and so tell a change over time from a change over the specimen.

It needs no range file.

<img src="user_guide/img/correlations_light.png" width="922" alt="The Correlations tab at its defaults: m/n on the x-axis against the time of flight on the y-axis, 200 bins each, the counts on a logarithmic color scale; the ions lie on one rising curve, with bright spots at the peaks.">

*The default, m/n against the time of flight, on the synthetic dataset: every ion lies on one
curve, since the time of flight grows with the square root of m/n; the peaks are its bright spots.*

<a id="correlations-how"></a>

### How to use it

1. Load a dataset ([Loading data](#getting-started-loading)) and open the tab **Correlations**. It
   computes at once, also before the tab is shown. While it computes, the mode, the quantities and
   the bins are grayed out.
2. Choose the quantity of the **x-axis** and of the **y-axis**, and the **Bins** of each.
3. For the PME against one quantity, set **Mode** to *PME profile (vs. x-axis)*: the y-axis and its
   bins are hidden, **Minimum ions per bin** appears. Choose the x-axis quantity, e.g. *Standing voltage*.
4. Drag a rectangle to zoom in, drag with the right mouse button to move the view; **Reset zoom** or
   a double click shows everything again.
5. In the histogram, adjust the color range on the color bar: drag its handles or click into it; a
   double click on the bar resets it. **Color min** and **max** set the same in counts.
6. Export the plot or its data with the button in the plot's top right corner, or with a right
   click on it ([Export](#correlations-export)).

<a id="correlations-settings"></a>

### Settings

"Remembered" means the program restores the value the next time the tab opens, for every dataset
([Remembered settings](#getting-started-remembered)); **Reset to defaults** sets every remembered
setting of this tab back to its default.

| Setting | Default | Remembered | What it does |
|---|---|---|---|
| **Mode** | 2D histogram | yes | *2D histogram*: the counts of two quantities. *PME profile (vs. x-axis)*: the PME per bin of the x-axis quantity, with its error over events. |
| **x-axis** | m/n | yes | The quantity on the x-axis, in both modes. |
| **Bins (x-axis)** | 200 | yes | Number of bins of the x-axis, from the smallest to the largest value of the quantity. For the multiplicity and the pulses since the previous event an upper limit (see below). Range 2 to 2000. |
| **y-axis** | Time of flight | yes | The quantity on the y-axis. Only in the 2D histogram. |
| **Bins (y-axis)** | 200 | yes | Number of bins of the y-axis, as for x. Only in the 2D histogram. |
| **Minimum ions per bin** | 100 | yes | Only in the PME profile: bins with fewer ions are left out, their PME and error being unreliable. Only the display changes, nothing is computed again. Range 1 to 1 000 000. |
| **Color min**, **max** | auto | no | Only in the 2D histogram (hidden in the PME profile, which has no color scale): the ends of the color scale, in counts. *auto*: from the 0.5 % to the 99.5 % point of the occupied bins. The handles of the color bar set the same. |
| **Reset zoom** | – | – | Shows the whole plot again (or double-click it). The zoom is not remembered. |

**Integer quantities.** For the multiplicity and the pulses since the previous event the bins are
centered on the whole numbers and each covers the same whole number of values; **Bins** is then an
upper limit. A line above the plot says how many bins were used and how many values each covers,
and, where the last bin reaches beyond the largest value, which values it covers.

<a id="correlations-reading"></a>

### Reading the result

**The 2D histogram.**

- A **curve** means the two quantities depend on each other, as m/n and time of flight do. A
  **cloud** means they do not.
- The **multiplicity** and the **pulses since the previous event** take whole numbers only: the
  histogram has one column or row per value (or per group of values), not a continuous band.
- The **pulses since the previous event** are those of the event an ion belongs to: every ion of an
  event has the value of its first ion ([method](#correlations-pslep)). Without that, every later
  ion of a multiple event would sit at 0.
- The **detector coordinates** are as recorded, without dithering: a quantity derived from them can
  show a comb of discrete values, which is the resolution of the file, not of the specimen.
- The **time of flight** is raw: against the m/n it scatters more where the standing voltage
  changed during the measurement.
- Bins without an ion are left empty (white), also on the logarithmic scale.

**The PME profile.**

<img src="user_guide/img/correlations_profile_light.png" width="922" alt="The PME profile over the standing voltage on the synthetic dataset: points with error bars scattered around a PME of about 0.7 from 4000 to 6000 V, without a trend.">

*The PME profile over the standing voltage on the synthetic dataset. The voltage rises linearly over
the acquisition there and the PME does not change: the points scatter within their errors around
one value.*

- Each point is the PME of the ions in one bin, with its statistical error over events
  ([The PME per bin and its error](#correlations-errors)). Bins with fewer than **Minimum ions per bin**
  ions are left out.
- **Against a quantity of the measurement's course** (the standing voltage, or z, which runs with
  the depth): a trend there means the PME changed over the measurement, which can come from the
  voltage, the laser or the specimen. A trend over a lateral position that does not show against the
  voltage points to the specimen.
- **Gaps or noisy points** of a quantity like the standing voltage are parts of the measurement with
  few ions, e.g. after an interruption. Raise **Minimum ions per bin** if they still show.
- **Against z** the profile is drawn over the depth: from the top of the reconstruction (the first
  ions, at 0 nm) at the left. The tooltip of the plot says how the direction was found.
- **Against the multiplicity** the PME is 0 at multiplicity 1 and 1 above it, by definition.
- Multiplicity and PME depend on the detection efficiency of the instrument; profiles of instruments
  with different efficiency are not comparable without correction
  ([Comparability between instruments](#multiplicity-comparability)).

<a id="correlations-method"></a>

### Method details

<a id="correlations-quantities"></a>

#### The quantities

Every quantity is a field of the `.epos` file, one value per ion
([The .epos file and the multiplicity convention](#file-formats-epos)), with two exceptions: the
**detector radius** is $\sqrt{x_\text{det}^2 + y_\text{det}^2}$, and the **multiplicity** is that of
the ion's event (the `ipp` of its first ion, repeated over the event). The **standing voltage** is
the field `v_dc`, the **time of flight** the raw `tof`, without the voltage or flight-path correction
that the m/n has. The derived quantities are computed when the histogram needs them, not kept: on a
dataset of 65 million ions each takes a quarter of a gigabyte.

<a id="correlations-pslep"></a>

#### Pulses since the previous event: forward-filled

The file records the pulse gap `pslep` only at the first ion of an event; every later ion of the
same event has 0 ([The pslep convention](#pulse-statistics-pslep)). That 0 is not a gap of zero
pulses; the value is simply not written. Binned as recorded, every later ion of every multiple event
would land in the bin that holds 0. That bin would then hold almost nothing but ions of multiple
events, and its PME would lie far above its neighbors': a pile-up from the recording convention, not a
property of the data.

The tab therefore gives every ion of an event the `pslep` of the event's first ion (a forward fill
over the event) before it bins, in the 2D histogram and in the PME profile alike. With it the first
bin falls in line with its neighbors. Mode 2 of the pair correlation needs the raw field and
refuses the filled one ([Mode 2](#pair-correlation-mode-2)).

<a id="correlations-bins"></a>

#### The bins

A continuous quantity gets **Bins** equal bins from its smallest to its largest value; the last bin
includes its upper edge, so the ions at the largest value are counted. A quantity with a single
value gets the range from that value to one above it.

An integer quantity (multiplicity, pulses since the previous event) gets bins centered on the whole
numbers, edges at $k \pm 0.5$. With at most **Bins** distinct values from the smallest to the
largest there is one bin per value; with more, each bin covers
$w = \lceil n_\text{values} / \text{Bins} \rceil$ values and there are as few bins as cover the
range, never more than **Bins**. The last bin then reaches beyond the largest value by the values
left to fill it, so all bins stay equally wide. Without this, equal bins over the range of a
whole-number quantity would hold two values in some bins and one in others, and the histogram would
show a comb.

The counts are whole numbers of ions, counted with `fast-histogram`
(`lime_apt.analysis.correlation.correlation_histogram`).

<a id="correlations-errors"></a>

#### The PME per bin and its error

The PME profile (`lime_apt.analysis.multiplicity.multiplicity_profile_by_field`) bins the x-axis
quantity into **Bins** equal bins from its smallest to its largest value and gives per bin

$$\text{PME} = \frac{n_{m > 1}}{n},$$

the ions of the bin in multiple events over all ions of the bin. Its error is taken over events, not
ions: the ions of one event are not independent, and an event contributes all of its ions in a bin
at once. The ratio estimator over events is that of
[Local fractions and composition](#statistics-local); the binomial formula
$\sqrt{\text{PME}(1-\text{PME})/n}$ would come out too small ([Errors over events](#statistics)).

The 2D histogram has no errors: its counts are the data. A Poisson error $\sqrt{N}$ for a bin would
hold for the ion counts only approximately, for the same reason.

<a id="correlations-export"></a>

### Export

- **Export plot…** (the button in the plot's top right corner, or right click on the plot): the plot
  of the current mode as PNG, SVG or PDF; in SVG and PDF a histogram is embedded as a lossless
  raster, axes and text stay vectors ([Exporting plots](#getting-started-export)). The file records
  the mode, the quantities and bins, that all ions are used and how the bins are laid; for the 2D
  histogram the edges of both axes and the number of bins used, with the color scale and its range;
  for the PME profile **Minimum ions per bin**, the definition of the PME and its error, and for a profile
  over z how the depth direction was found.
- **Export data…** (same menus): the 2D histogram as CSV, one row per bin (`x_low`, `x_high`,
  `y_low`, `y_high`, `value`), the value in ion counts whatever the color scale; a bin without an ion
  is 0 ([Exporting the data](#export-data)). The PME profile: one row per bin shown, i.e. with at
  least **Minimum ions per bin** ions (`x` the bin center in the unit of the quantity, `y` the PME, `error`
  its error over events).
- Only the plot of the current mode can be exported; the other one is not shown.

<a id="pair-correlation"></a>

## 9. Pair correlation

<a id="pair-correlation-what"></a>

### What it shows

How far apart on the detector the ions of one event land, compared with ions that did not evaporate
together. The tab has two modes:

- **g(r), event mixing** (mode 1): the distribution of the detector distances of all pairs of ions
  within multiple events, divided by that of pairs formed from different events of the same
  multiplicity close in time, with error bars. $g = 1$ means the ions of an event land no
  differently from unrelated ions; $g > 1$ at small distances that they land close together
  ([Mode 1](#pair-correlation-mode-1)).
- **Multiples vs. successive singles** (mode 2): the distances within multiple events next to the
  distances between two single events that follow each other within a few pulses, both normalized
  to area 1 ([Mode 2](#pair-correlation-mode-2)). If successive single hits land close together
  too, the specimen evaporates from site to site, and closeness within an event alone proves no
  correlation.

Both modes can be restricted to a range of multiplicities. It needs no range file.

<img src="user_guide/img/pair_correlation_light.png" width="922" alt="The Pair correlation tab in mode g(r): g on a logarithmic axis falling from about 20 at the smallest distances through 1 at about 14 mm to 0.001 near 30 mm, with error bars, and the dashed line at g = 1.">

*Mode 1 on the variant of the synthetic dataset whose hits of an event land around a common point
(spread 4 mm): $g$ is far above 1 within a few millimeters and falls below 1 beyond, where the
control, spread over the whole detector, has most of its pairs
([About the screenshots](#appendix-screenshots)).*

<a id="pair-correlation-how"></a>

### How to use it

1. Load a dataset ([Loading data](#getting-started-loading)) and open the tab **Pair correlation**.
   It computes when it is shown for the first time; the pairs of ions within events are formed once
   per dataset and shared with the Saxey and Dead time tabs.
2. Read $g(r)$ ([Reading the result](#pair-correlation-reading)). A line above the plot says how many
   multiple events had no partner of their multiplicity within the window; they are left out of
   both distributions.
3. Switch **Mode** to *Multiples vs. successive singles* to compare with successive single hits; the
   field next to it becomes **Maximum pulse gap N**. Each mode keeps its own value.
4. Restrict **Multiplicity** to see one class of events, e.g. *from* 2 *to* 2 for the doubles alone:
   an event of $m$ ions has $m(m-1)/2$ pairs, so without a restriction the large events weigh most.
5. Zoom: drag a rectangle; drag below the x-axis or beside the y-axis to zoom that axis alone; Ctrl +
   mouse wheel zooms, the right mouse button drags the view. A double click, or **Reset zoom**, shows
   everything again; a double click on an axis resets only it. The zoom is kept when the plot is
   computed again and reset when the mode changes. To pin the y-axis, type its ends into **y-axis**.
6. Export the plot or its data with the button in the plot's top right corner, or with a right click
   on it ([Export](#pair-correlation-export)).

<a id="pair-correlation-settings"></a>

### Settings

"Remembered" means the program restores the value the next time the tab opens, for every dataset
([Remembered settings](#getting-started-remembered)); **Reset to defaults** sets every remembered
setting of this tab back to its default. Number fields take a point as the decimal separator,
whatever the language of Windows.

| Setting | Default | Remembered | What it does |
|---|---|---|---|
| **Mode** | g(r), event mixing | yes | *g(r), event mixing*: the distances within events over those of a control. *Multiples vs. successive singles*: the distances within events next to those of successive single events. |
| **Window** | 100 multiple events | yes | Mode 1: the control partner of an event is another event of the same multiplicity at most this many multiple events before or after it, close enough in time that a drift of the hit positions over the measurement does not enter the control. Range 1 to 1 000 000. |
| **Maximum pulse gap N** | 1 | yes | Mode 2: two successive single events are paired only if the second comes at most N pulses after the first; 1 means directly consecutive pulses. Range 1 to 1 000 000. |
| **Multiplicity** (*from* … *to*) | 2 to the largest multiplicity of the dataset | yes | Only pairs of events of these multiplicities ([Multiplicity range](#pair-correlation-multiplicity-range)). Mode 1: the real pairs and their controls; mode 2: the curve of the multiple events only. The full range is the default and is not stored; a remembered range beyond this dataset's largest multiplicity falls back to it. |
| **Bin width** | 0.20 mm | yes | Width of a distance bin. Fine enough for the structure within the first millimeter; with 1 mm bins it is averaged into one bin. Range 0.01 to 20 mm. |
| **y-axis** (*from* … *to*) | auto | no | The ends of the visible y range; *auto* fits it to the data shown, a value pins it. Zooming with the mouse sets both back to *auto*. |
| **Logarithmic y-axis** | on | yes | Shows values that differ by orders of magnitude, the excess at small distances and the values below 1 far out, both. Zero cannot be shown on it: $g = 0$ points are left out, empty density bins are drawn at the bottom of the axis, and an error bar reaching 0 runs to the bottom. |
| **Reset zoom** | – | – | Shows the whole plot again and sets the y-axis fields back to *auto* (or double-click the plot). |

The control of mode 1 is drawn with 10 mixes and a fixed seed; neither is a setting.

<a id="pair-correlation-reading"></a>

### Reading the result

**Mode 1, $g(r)$.** Points with error bars from the counts of both distributions, and a dashed line
at $g = 1$.

- **$g = 1$**: the ions of an event land no differently from ions of neighboring, unrelated events.
- **$g > 1$ at small distances**: ions of one event land close together, e.g. through correlated
  evaporation or molecular dissociation. Both distributions are normalized to their number of
  pairs, so a strong excess at small distances pushes $g$ below 1 further out; the logarithmic axis
  shows both.
- **A dip at the smallest distances** can be the dead time of the detector or the origin of the
  ions (ions from neighboring sites arrive a certain distance apart). The Dead time tab tells the two
  apart: the dead time removes only pairs that also arrive close together in time
  ([Interpretation](#pair-correlation-interpretation)).
- **Few pairs** far out give large error bars and scattered points; a wider **Bin width** helps.
- Events without a partner of their multiplicity in the window are left out of both distributions;
  the line above the plot gives their number. They are few, mostly of high multiplicity.

**Mode 2.** Two step curves, normalized to area 1: the distances within multiple events (solid) and
between successive single hits (dashed); the legend gives the number of pairs of each.

<img src="user_guide/img/pair_correlation_mode2_light.png" width="922" alt="Mode 2 of the Pair correlation tab: the density of distances within multiple events peaks at about 6 mm and falls off by 25 mm, the density of successive single hits, up to 50 pulses apart, rises slowly to a broad maximum near 30 mm and ends near 75 mm.">

*Mode 2 on the same variant, Maximum pulse gap N set to 50 (its events rarely come in consecutive
pulses). The ions of an event land within a few millimeters of each other; successive single hits
land anywhere on the detector, so their distances follow the geometry of the detector alone.*

- **Same shape**: successive single hits land as close together as the ions of an event; the
  closeness within events is then no evidence of a correlation in itself.
- **Multiples closer**: the ions of an event land closer together than ions of successive pulses.
- The two curves are compared by their shape: an excess at one distance entails a deficit at
  another. A deficit of the multiples at the smallest distances is not by itself a loss to the dead
  time ([Reading mode 2](#pair-correlation-observation)).
- A pulse gap of 1 is read as the next pulse; where the acquisition writes one burst as two events,
  such a pair is one burst ([Events split across pulses](#multiplicity-split-events)).

**Comparisons.** The observed multiplicity is the binomially thinned true one: which events are
multiple and which single depends on the detection efficiency, so curves of instruments with
different efficiency are not directly comparable
([Comparability between instruments](#multiplicity-comparability)).

<a id="pair-correlation-method"></a>

### Method details

The raw distribution of the distances between ions of an event mainly shows
how the detector is illuminated. Two ways to take that out are the two modes of
the tab: a control from other events (mode 1) and a comparison with
successive single events (mode 2).

<a id="pair-correlation-mode-1"></a>

#### Mode 1: g(r) with event mixing

Only the quotient against a control distribution of pairs from *different* events separates
geometry from physics; it corresponds to the pair correlation function $g(r)$ of scattering
physics.

Only multiple events are considered (multiplicity $m \ge 2$), numbered in
time order (index in the list of multiples). Real pairs are all ion pairs
$(k, l)$, $k \lt l$, within an event. For the control, each event $i$ randomly
chooses a partner event $j \ne i$ of the same multiplicity $m$ whose multiple
index is at most $W$ away from $i$. Drawing is done only from the candidates
actually present; at the beginning and end of the dataset there are fewer,
and nothing is cut off at the first or last event. For every real pair of $i$
a control pair is formed from a randomly chosen ion of $i$ and a randomly
chosen ion of $j$, both positions drawn independently of each other. This is
repeated ten times per event with newly drawn partners (`CONTROL_MIXES`).

$$
g(r) = \frac{n_\text{real}(r) / N_\text{real}}{n_\text{control}(r) / N_\text{control}}
$$

with Poisson error from both histograms, distances in the detector plane.

The same multiplicity ensures that control and real pairs have the same ion
population. The earlier random control, in contrast, also drew on single
events: on synthetic data with 60 % single events, 75 % of its pairs
contained an ion from a single event, the real pairs never. Events without a
partner of their multiplicity in the window drop out of **both**
distributions, including their real pairs, so that the real and the control
distribution have exactly the same multiplicity mix. The view states the
number of excluded events and pairs.

<a id="pair-correlation-interpretation"></a>

#### Interpretation

$g = 1$ means the ions of an event are not located any
differently from ions of neighboring, independent events. A dip of $g$ at
the smallest distances can come from the dead time of the detector, which
does not register two ions arriving close together ([Dead-time analysis: direct evidence](#dead-time-evidence)); the control
pairs always come from different pulses and do not know this gap. It can
equally come from the origin of the ions: ions that leave neighboring sites
of the specimen arrive a certain distance apart, which leaves fewer pairs at
the very smallest distances without any loss in the detector. The
time-of-flight difference of the pairs tells the two causes apart, since the
dead time only acts on pairs that also arrive close together in time, and so
do single events of successive pulses, which never flew together. A third cause
would be a repulsion of the ions in flight, which pushes the pairs of an event
apart too. A study of the repulsion within an event (study not yet published) compared, on
measured data, the pairs of one pulse with single events of successive pulses,
by time-of-flight difference and by the product of the charges, and the
fragments of molecular ions that dissociated in flight, which start from the
same site. $g \gt 1$
shows that ions of the same event preferentially land close together, for
example through correlated evaporation or molecular dissociation. Since both
distributions are normalized to their total pair count, a strong excess at
small distances pushes $g$ below 1 at large distances. The view therefore
shows a logarithmic y axis by default in both modes, which makes both
visible, and uses bins of 0.2 mm, fine enough for the structure within the
first millimeter: with bins of 1 mm the maximum of $g$ within the first
millimeter and the fall towards the smallest distances are averaged into one
bin. With the earlier fixed positions $k/l$ of the control the values at small
distances differed by about 10 to 15 %; from about 1.4 mm on both controls agree.

<a id="pair-correlation-mode-2"></a>

#### Mode 2: multiples against successive singles

Curve A contains the
distances of all ion pairs within multiple events, that is, the same real
pairs as in mode 1. Curve B contains, for every event pair $(e, e+1)$ in
which both are single events and $\text{pslep}(e+1) \le N$ holds, the
distance of the two ions. Since only directly successive events are paired,
there is never a multiple event in between. Both curves are normalized to
area 1 and directly comparable on the same bins, in detector space. The
default is $N = 1$, that is, only directly successive pulses.

If even successive single hits lie close together, the specimen evaporates
locally from site to site, and the proximity within multiple events alone is
no evidence of a correlation.

<a id="pair-correlation-observation"></a>

#### Reading mode 2

Since both curves are normalized to area 1, mode 2 is a comparison of shape: an excess at one
distance entails a deficit at another. A deficit of the multiples at the smallest distances is not
by itself a loss of close pairs to the dead time. Compare like with like: where most of the
multiple pairs are two different species with a time-of-flight difference far above the dead time,
and the same two species in successive pulses also lie on a ring with fewer pairs inside it,
although the two ions never flew together, the ring comes mostly from the origin of the ions (the
two species are neighbors in the lattice). What a ring within one pulse has beyond that is an upper
limit for a repulsion in flight and can equally come from different neighbors evaporating together
than from pulse to pulse. The two
curves compare all kinds of ion pairs at once, and they differ in composition: curve B can contain
a larger share of pairs of two equal ions, which in successive pulses lie closer together and
without such a gap. Within one pulse those pairs have time-of-flight differences of a few tens of
nanoseconds at most, where a loss to the dead time cannot be excluded
([Dead-time analysis: direct evidence](#dead-time-evidence)); the dead time may thus still enter
through the composition of curve A.

<a id="pair-correlation-multiplicity-range"></a>

#### Multiplicity range

In both modes, "Multiplicity: from … to
…" restricts the real pairs to events with
$m_\text{min} \le m \le m_\text{max}$; the multiplicity of a pair is that of its event
(`pairs_in_multiplicity_range`). The default is the full range, 2 up to the
largest multiplicity of the dataset; it gives the same result as no
restriction at all. Only the pairs are restricted, not the events. In mode 1
the control therefore remains event mixing with partners of the same
multiplicity, and because the partner has the multiplicity of its event, the
control pairs also come from the chosen range. The window $W$ continues to
count all multiple events, whatever their multiplicity; the time span from
which partners come thus does not depend on the range. The stated numbers of
excluded events and pairs refer only to the chosen events. In mode 2 only
curve A, the multiples, is restricted; curve B, the successive single hits,
remains unchanged. This is needed because an event of multiplicity $m$
contributes $m(m-1)/2$ pairs: without restriction higher multiplicities have
disproportionate weight, and with it one can check, for example, whether
double events alone show the same deficit at small distances as the higher
multiplicities ([Reading mode 2](#pair-correlation-observation)).

<a id="pair-correlation-export"></a>

### Export

- **Export plot…** (the button in the plot's top right corner, or right click on the plot): the plot
  as PNG, SVG or PDF ([Exporting plots](#getting-started-export)). The file records the mode, the
  window or the maximum pulse gap, the bin width, the multiplicity range, the y-axis range and
  whether it is logarithmic, for mode 1 the control (event mixing with events of the same
  multiplicity, 10 mixes, seed 0), and that the detector coordinates are taken as recorded (no
  dithering).
- **Export data…** (same menus), mode 1: one row per bin with a $g$ (`x` the bin center in mm,
  `y` the value of $g$, `error` its error). A bin without a control pair has no $g$ and no row; a
  bin with $g = 0$ has its row with 0, also on the logarithmic axis, which cannot draw it. Mode 2: both curves in
  long format, the column `series` naming each (`Within multiple events`, `Successive single
  hits`), one row per bin (`x_low`, `x_high` in mm, `y` the density in 1/mm). An empty bin is 0,
  also where the logarithmic axis draws it at the bottom ([Exporting the data](#export-data)).

<a id="coevaporation"></a>

## 10. Co-evaporation

<a id="coevaporation-what"></a>

### What it shows

Which species evaporate together. For the events of one multiplicity the tab counts every
combination of species (an event of two ions of Co and one of Nb is the combination Co + Co + Nb)
and sets it against the number expected if the ions were distributed over the events at random
([Question and null hypothesis](#coevaporation-null)). It shows

- the reduced chi-squared $\chi^2/\text{df}$ of the multiplicity: one number for whether the
  combinations deviate from chance ([Overall statistic](#coevaporation-statistic)),
- a table of the combinations with their observed and expected counts, the standardized **residual**
  (how certain a deviation is) and the **enrichment** observed/expected (how large it is),
- for the doubles (multiplicity 2) a species × species **matrix** of the residual or the
  enrichment, on a diverging color scale.

It needs a range file; without one the tab only says so.

<img src="user_guide/img/coevaporation_light.png" width="922" alt="The Co-evaporation tab for multiplicity 2: chi-squared over df 2.35 with df 6 and 10 combinations, the table of combinations sorted by the absolute residual, CoNb + CoNb at the top with residual 2.79, and the species matrix of the residual with Al, Co, CoNb and Nb on both axes.">

*The doubles of the synthetic dataset. Its species are drawn independently onto the events, so
the residuals stay within a few units of 0. The fragments of most of its decays CoNb²⁺ → Co⁺ + Nb⁺
land between the peaks, outside every range, and an event with an unranged ion is left out: the
decays do not show as an excess of Co + Nb.*

<a id="coevaporation-how"></a>

### How to use it

1. Load a dataset with its range file ([Loading data](#getting-started-loading)) and open the tab
   **Co-evaporation**. It computes when it is shown for the first time, for the doubles.
2. Read $\chi^2/\text{df}$ at the top and the table, which starts sorted by the absolute residual,
   the most conspicuous combinations first. Click a column header to sort by that column (numbers as
   numbers, empty cells last), click again to reverse the order; the sorted column's header carries
   ▲ or ▼. The order is kept when the table is filled again.
3. For the doubles, read the matrix beside the table; choose with **Matrix value** whether its
   colors show the residual or the enrichment. Adjust the color range on the color bar (drag the
   handles or click into it, a double click resets it) or in **Color ±**.
4. Choose another **Multiplicity** to see the triples and larger events; the matrix gives way to a
   note, since a combination of three or more species is not a pair.
5. A species deselected in the **Species selection** list counts as unranged: the events with one of
   its ions are left out.
6. Copy the table with Ctrl+C or a right click ([Copying tables](#getting-started-copy-tables));
   export the matrix with the button in its top right corner or a right click on it
   ([Export](#coevaporation-export)).

<a id="coevaporation-settings"></a>

### Settings

"Remembered" means the program restores the value the next time the tab opens, for every dataset
([Remembered settings](#getting-started-remembered)); **Reset to defaults** sets every remembered
setting of this tab back to its default.

| Setting | Default | Remembered | What it does |
|---|---|---|---|
| **Multiplicity** | 2 | yes | Only events of this multiplicity are analyzed: each event's sorted species is one combination, compared with the expectation from the species fractions among the ions of this same multiplicity. Range 2 to the largest multiplicity of the dataset; a remembered value beyond this dataset's largest multiplicity is not applied. Grayed out while the analysis runs. |
| **Matrix value** | Residual | yes | What the matrix's colors show: the residual (scale centered on 0) or the enrichment (centered on 1, no enrichment). Only the display changes. |
| **Color ±** | auto | no | Half-width of the matrix's color scale, symmetric about its center. *auto*: the 99.5 % point of the absolute deviation. The handles of the color bar set the same. |

Fixed, not settings: a combination enters the table and $\chi^2$ if it was observed or its
expectation is at least 1 event; the others are counted in the line below the table. An event with
an unranged or ambiguous ion is left out as a whole.

<a id="coevaporation-reading"></a>

### Reading the result

<a id="coevaporation-reading-table"></a>

#### The table, the matrix and $\chi^2/\text{df}$

| Column | Meaning |
|---|---|
| Species combination | The species of the event, sorted (Co + Nb is the same combination as Nb + Co). |
| Observed | Events of this combination. |
| Expected | Events expected if the species were distributed over the events at random, from their fractions among the ions of this multiplicity ([Multinomial instead of hypergeometric](#coevaporation-multinomial)). |
| Residual | The standardized residual $(O - E)/\sqrt{E(1-p)}$: how many standard deviations the observation lies from the expectation; approximately a standard normal quantity under the null hypothesis, with a somewhat smaller spread ([The factor (1 − p) in the residual](#coevaporation-residual)). |
| Enrichment | Observed / expected, with "×": how large the deviation is. 1 is no enrichment. |

- **Residual and enrichment answer different questions.** A frequent combination can have a large
  residual at an enrichment of 1.05, a rare one an enrichment of 3 at a residual of 1. Read both.
- **$\chi^2/\text{df}$** close to 1: the combinations of this multiplicity are what chance gives; far
  above 1: they deviate more than counting statistics explain. df already accounts for the species
  fractions estimated from the same ions. With the large event counts of a measurement even a small
  deviation gives a large $\chi^2$; compare multiplicities by the effect, not by a p value (below).
- **The line below the table** counts the combinations left out (neither observed nor expected at
  least once) and their expected events together.
- **The matrix** (doubles only) shows the same values as the table, the cell (A, B) and (B, A) the
  same combination: red where the pair is more frequent than chance (residual above 0, enrichment
  above 1), blue where it is rarer. A cell without a value (neither observed nor expected) is empty.
  On the diagonal are the pure repetitions of one species.
- **Left out**: every event with an unranged or ambiguous ion. A species that evaporates with a delay
  loses events this way, so its residuals come out too small
  ([Question and null hypothesis](#coevaporation-null)).
- The observed multiplicity depends on the detection efficiency: tables of instruments with
  different efficiency are not directly comparable
  ([Comparability between instruments](#multiplicity-comparability)).

<a id="coevaporation-reading-residuals"></a>

#### Large residuals and repeated species

**Effect size, not the p value.** With the large event counts of a measurement the p value is
practically zero at every multiplicity and does not distinguish them. Only the effect measure
$\chi^2/n$ shows whether the deviation from the random distribution is immaterial or substantial,
and it can change strongly from one multiplicity to the next: compare the multiplicities by
$\chi^2/n$, not by the p value.

**Repetitions of the same species.** **Pure repetitions of the same species** (an event of two
or more ions of one species) can show a systematic deficit across all multiplicities: two ions of
equal mass have almost equal time of flight, and the detector preferentially loses one of two ions
arriving close together in time. The same loss shows as negative significance at the species nodes
of the correlation-normalized Saxey histogram ([The correlation-normalized histogram](#saxey-normalized)) and directly in
the dead-time histogram ([Dead-time analysis: direct evidence](#dead-time-evidence)); check those before reading such a
deficit as co-evaporation.

**Extreme positive residuals** at higher multiplicities — they can exceed 1000 — are, in contrast,
no signal but the limiting case of a single observation against a vanishing expectation; they
typically concern combinations with trace elements. For a ranking, sort by the observed count as well
(click its header): the minimum expectation of 1 event decides only which unobserved combinations are
listed.

<a id="coevaporation-method"></a>

### Method details

<a id="coevaporation-null"></a>

#### Question and null hypothesis

For events of a fixed multiplicity $k$, it is counted which species
combinations occur. The comparison is with the expectation under the null
hypothesis that the ions are distributed randomly over the events.
Systematic deviations mean that certain species preferentially evaporate
together.

The observation unit here is the **event**, and events are independent of
each other. The cluster problem from [Statistics: errors over events](#statistics) therefore does not occur here.

**Limitation: events with an unranged ion are dropped.** An event that
contains an unranged or ambiguous ion is left out as a whole, not just that
ion (with `include_unranged=True` in the function, unranged and ambiguous ions
are two pseudo-species of their own): a partial combination would misrepresent the event's composition. The
analysis is therefore one of the events whose ions all lie in ranges. Species
that co-evaporate with a delay lose events preferentially this way: their ions
evaporate after the pulse, but their time of flight is measured from the pulse,
so their m/n is wrong and they fall into peak tails or, as background, outside
the ranges. Their
residuals are therefore underestimated: exactly the co-evaporation with a
delayed species is what is missing from the counted events. See also
[Schiester et al. 2025](#ref-schiester-2025) on out-of-sync co-evaporation, a related question that
LIME does not analyze.

<a id="coevaporation-multinomial"></a>

#### Multinomial instead of hypergeometric

The exact expectation is hypergeometric: drawing without replacement from the ion pool. Computed
via binomial coefficients it overflows at high multiplicities: the number of ways to draw 8 ions
from a pool of tens of thousands is no longer representable.

For a pool of tens of thousands of ions and a draw of a few, the finite
population correction is negligible. The multinomial probability is therefore
used,

$$p_c = \frac{k!}{n_1!\cdots n_s!}\prod_j f_j^{n_j},$$

with $f_j$ the share of species $j$ among the ions of this multiplicity.
Calculated in logarithms, nothing overflows, and the procedure works for
every multiplicity.

<a id="coevaporation-residual"></a>

#### The factor $(1-p)$ in the residual

The Pearson residual $(O-E)/\sqrt{E}$ presupposes
Poisson statistics, but the cells are coupled multinomially: the sum of all
counts is fixed. The quantity used is therefore the standardized residual

$$r_c = \frac{O_c - E_c}{\sqrt{E_c \cdot (1 - p_c)}},$$

which would be standard normally distributed under the null hypothesis if the species fractions were
known ([Haberman 1973](#ref-haberman-1973); [Agresti 2013](#ref-agresti-2013)). It is called *standardized* here
because the fractions are estimated from the same data: the denominator does not account for this
estimation, as Haberman's residual, adjusted for the estimated parameters, does. The spread of $r_c$
under the null hypothesis is therefore smaller than 1, with few species noticeably so, and a residual
understates rather than overstates how far a combination lies from chance.

For rare combinations the difference is negligible, for frequent ones
considerable: for a combination with $p_c = 0.35$ the correct denominator is
smaller by the factor $\sqrt{1-0.35} = 0.81$, so the residual is 23 % larger.

<a id="coevaporation-statistic"></a>

#### Overall statistic

In addition a chi-squared is formed over all considered cells. The degrees of
freedom are reduced by the number of estimated species fractions, since these
come from the same data. This gives a single number for the question whether
the co-evaporation is random.

Since the number of possible combinations grows combinatorially, only cells
are considered that were observed or exceed a minimum expectation. The number
and summed expectation of the omitted cells are reported as well.

<a id="coevaporation-errors"></a>

#### Error calculation

The residual and the overall statistic come from Poisson and multinomial counting statistics. A
spread over the whole set of combinations is not used as the uncertainty of a single combination: it describes how different the combinations
are from each other, not how well one of them is measured.

<a id="coevaporation-export"></a>

### Export

- **Export plot…** (the button in the matrix's top right corner, or right click on the matrix): the
  matrix with its color bar as PNG, SVG or PDF, the plot area square
  ([Exporting plots](#getting-started-export)). The file records the multiplicity, the matrix value,
  which events are used (exactly this multiplicity, an event with an unranged or ambiguous ion left
  out), the minimum expectation of a combination (1.0), that the expectation is multinomial from the
  species fractions of this multiplicity, and the color scale with its range.
- **Export data…** (same menus): the matrix as CSV, one row per cell (`x_low`, `x_high`, `y_low`,
  `y_high`, the species `x_label` and `y_label`, and `value`, the residual or the enrichment as
  chosen); both cells of a pair, (A, B) and (B, A), are written. A cell without a value is an empty
  field ([Exporting the data](#export-data)).
- The matrix exists for the doubles only; for larger events there is no plot to export.
- The table is copied with Ctrl+C or a right click: all five columns, as shown, in the order shown
  ([Copying tables](#getting-started-copy-tables)).

<a id="succession"></a>

## 11. Succession

<a id="succession-what"></a>

### What it shows

Which species follows which in the next event, how soon and how close on the detector. For every
ordered pair of classes A → B (A the species of an event, B that of the event after it) the tab
measures five quantities, each against a control:

- **Pulse gap**: the pulses between the two events, divided by the local mean (1 = average);
- **P(next pulse)**: the share of the pairs that come in consecutive pulses;
- **P(< 2 mm)**, **P(< 5 mm)**: the share whose two ions land that close on the detector;
- **Count**: the number of pairs.

It shows them as a matrix, row = predecessor, column = successor, colored by the excess over the
control (or by z, the excess over its error, or by the direction difference (A → B) − (B → A)),
with a field beside it that holds every number of the cell under the mouse. Above the matrix: the
**baseline**, the same quantity for all successive events pooled, which almost every cell carries,
and how many pairs the matrix holds. By default only pairs of two single events are used; the
classes are the species with enough single events, plus "other", "unranged" and "ambiguous"
([Method details](#succession-method)).

It needs a range file; without one the tab only says so.

<img src="user_guide/img/succession_light.png" width="922" alt="The Succession tab on a synthetic dataset with Co built in after Al: the matrix of the excess of P(&lt; 2 mm), one cell Al to Co dark red and held with a double frame, the others near the baseline; the detail field shows for Al to Co a P(&lt; 2 mm) of 0.51 against 0.0014 for the partner control, P(next pulse) 0.60, a pulse gap of 0.43, and for the reverse order Co to Al values at chance.">

*The variant of the synthetic dataset in which a share of the single Al events is followed by a Co
ion in the next pulse, about 1 mm away ([About the screenshots](#appendix-screenshots)). The cell
Al → Co stands out against the baseline and is held (double frame); the field beside the matrix
shows it closer, sooner and more frequent than its controls, and the reverse order Co → Al at
chance.*

<a id="succession-how"></a>

### How to use it

1. Load a dataset with its range file ([Loading data](#getting-started-loading)) and open the tab
   **Succession**. It computes when it is shown for the first time: seconds on a few million events,
   tens of seconds on tens of millions.
2. Read the baseline above the matrix, then the matrix: a cell that stands out against the baseline
   and against its row, column and the reverse order ([Reading the result](#succession-reading)).
3. Move the mouse over a cell: the field beside the matrix (below it in a narrow window) shows all
   its numbers. Click a cell to hold it; click it again, or beside the matrix, to release it.
4. Choose the **Quantity** and with **Show** the excess or z. Tick **Direction difference** to see
   which order is preferred; it is not offered for the count.
5. With many species, raise **Minimum single events** to pool the rare ones into "other". Tick
   **All events (slow)** to use the events of every multiplicity, not only single events.
6. Adjust the color range on the color bar (drag the handles or click into it; a double click
   resets it) or in **Color ±**.
7. Export the matrix with the button in its top right corner, or with a right click on it
   ([Export](#succession-export)).

Quantity, Show, the direction difference and the color scale change only the display; Minimum single
events, Permutations and All events compute again, each combination once (results are kept per
dataset). A change of the species selection or of the range file while the tab is hidden is
computed at the next showing.

<a id="succession-settings"></a>

### Settings

"Remembered" means the program restores the value the next time the tab opens, for every dataset
([Remembered settings](#getting-started-remembered)); **Reset to defaults** sets every remembered
setting of this tab back to its default.

| Setting | Default | Remembered | What it does |
|---|---|---|---|
| **Quantity** | P(< 2 mm) | yes | The quantity of the cells: pulse gap, P(next pulse), P(< 2 mm), P(< 5 mm) or count. Display only. |
| **Show** | Excess over control | yes | *Excess over control*: the cell's value minus its control. *z (excess / error)*: that excess over its error. With the direction difference the entries read *Difference* and *z (difference / error)*. Display only. |
| **Direction difference (A → B) − (B → A)** | off | yes | Shows (A → B) − (B → A) instead of A → B: positive where B follows A more than A follows B. Needs both orders to have at least 200 pairs; zero on the diagonal. Not offered for the count, which carries no direction. Display only. |
| **Minimum single events** | 5000 | yes | A species with at least this many single events gets a class of its own; rarer ranged species are pooled as "other", ions outside every range as "unranged", ions in the ranges of several species as "ambiguous". Fewer classes read better; a class with few events has cells below 200 pairs, which stay empty. Range 1 to 10 000 000. |
| **Permutations** | 3 | yes | How often the events are permuted at random for the control of the pulse gap, P(next pulse) and the count. The error contains the spread of the control over the permutations, so at least 2; three or more give a stable error. A larger number adds only the permutations not computed yet. Range 2 to 50. |
| **All events (slow)** | off | yes | Not only pairs of two single events: every ion of one event with every ion of the next, weighted so that each pair of events counts once. Several times slower (minutes on the largest datasets). Pairs with an event of 8 or more ions are left out either way. |
| **Color ±** | auto | no | Half-width of the color scale, symmetric about its center: the baseline for an excess, 0 for z and the direction difference. *auto*: the 99.5 % point of the absolute deviation. The handles of the color bar set the same. |

Fixed, not settings: blocks of 1000 events for the permutations, a window of ±500 events for the
local mean of the pulse gap and for the partner of the distance control, 200 bootstrap replicates,
the seed, and 200 pairs as the least for a cell.

<a id="succession-reading"></a>

### Reading the result

- **The baseline first.** Successive events land close together whatever their species, because
  evaporation proceeds in local bursts. The line above the matrix gives this baseline, value
  against control, and the color scale of an excess is centered on it, not on 0. A cell is read
  against the baseline and against its neighbors: its row, its column and the reverse order.
- **A cell that stands out** in one quantity says that B follows A differently from the other pairs:
  more often in the next pulse, after a shorter gap, or closer on the detector. Check it in the other
  quantities and in the field: a large excess with a small error (large z) in several of them.
- **The direction difference** is the only display that shows an order. More transitions A → B than
  B → A in the count are bookkeeping or a cycle over further classes, not a finding about the pair
  ([Method details](#succession-method)).
- **Gray cells** have fewer than 200 pairs in this order (for the direction difference, in either);
  the field says why. Raise **Minimum single events** to pool rare species.
- **The values in the cells** are rounded as in the field (z to one decimal) and left out where a
  cell is too small for them; the field always has the numbers.

**The field beside the matrix.** For the cell under the mouse (or the held one): the number of
pairs; a table of all five quantities with value, control, excess ± error and z, the quantity chosen
highlighted, and below it what the control is; the same for the reverse order; and the direction
difference ± error with its z.

**The line about the pairs** above the matrix says how many pairs of consecutive events there are,
how many the matrix holds (the pairs of two single events, or with **All events** every pair), and
how many involve an event of 8 or more ions: those are left out and not interpreted, since large
bursts are often written as two events in consecutive pulses
([Events split across pulses](#multiplicity-split-events)).

**What the matrix does not say**: no cause (whether A triggers B or both are steps of one local
sequence), no lattice site ("same place" is the detector, 2 mm is no atomic distance), no energy (the
pulse gap is the time to the next registered event). Which events are single events depends on the
detection efficiency, so matrices of instruments with different efficiency are not directly
comparable ([Comparability between instruments](#multiplicity-comparability)).

<a id="succession-method"></a>

### Method details

The co-evaporation analysis ([Co-evaporation: method details](#coevaporation-method)) looks at species that evaporate
*together*, in one event. The successor matrix looks at the order in time.
For every ordered pair of classes A → B it asks:
- how often an event with A is followed by an event with B,
- how soon (pulse gap),
- how close the two ions land on the detector.

Every quantity is set against a control. Function:
`analysis.succession.successor_matrix`. The basis is a study of the pulse gap
(study not yet published), which also applied the matrix to measured data. It checked the matrix
with random labels: z values of mean ≈ 0 and spread ≈ 1 (below).

**Pairs and classes.**
- **Slot:** slot k is the pair of successive events (k, k+1).
- **Pulse gap:** the slot carries the raw pulse gap `pslep(k+1)` (stored only
  at the first ion, [The .epos file and the multiplicity convention](#file-formats-epos)), divided by the mean of all gaps over ±500
  events. An evaporation rate drifting over the measurement thus does not
  appear as an effect; 1 is the local average.
- **Next pulse:** means `pslep(k+1) = 1`.
- **First variant:** both events are single events, the class is the species.
  Species with at least 5000 single events (parameter) get a class of their
  own, most frequent first. Rarer ranged species form "other", unranged ions
  (outside every range, −1) "unranged" and ambiguous ions (in the ranges of
  several species, −2) "ambiguous", as in the composition ([The three variants](#multiplicity-variants)). "Other",
  "unranged" and "ambiguous" exist only if they have members.
- **Second variant** (`all_events=True`): every ion from e is paired with
  every one from e+1, with the weight 1/(m_e · m_e+1).
  - Every event pair thus counts once in total. Otherwise a few events of high
    multiplicity, with their m_e · m_e+1 ion pairs, would determine the cells
    of their species.
  - Pairs with an event of m ≥ 8 enter no cell and are only counted: a large
    burst can be written as two events in consecutive pulses ([Events split across pulses](#multiplicity-split-events)),
    and P(next pulse) of a pair with such an event is then partly this and not
    a succession. The study of the pulse gap (study not yet published) looked for this limit in the
    ratio of the event counts of neighboring multiplicities on measured data.
- **Quantities per cell:** number of pairs, mean normalized pulse gap,
  P(next pulse), P(detector distance < 2 mm) and P(< 5 mm).

**Controls.**
- **Order** (count, pulse gap, P(next pulse)): the events are randomly
  permuted within blocks of 1000 successive events, five times (at least
  twice: the spread of the control over the permutations enters the error and
  cannot be estimated from a single one, the error would come out too small;
  the function rejects fewer than two with an error message). The pulse gaps
  stay at their slot, the events move with species and location. What is
  shown is what a random order of the same events in the same section of the
  measurement would give.
- **Partner** (detector distance): the second ion of each pair is replaced by
  an ion of the same class from a random event in the window of ±500 events
  around the first. Excluded are the first event itself and its true
  successor. The comparison is made per pair.

  The partner control answers how close A and a B from temporal proximity land
  anyway. Different distributions of the species on the detector (poles, zone
  lines) are thus in the control, not in the excess.

**Error.**
- **Block bootstrap** ([Künsch 1989](#ref-kuensch-1989)) over the measurement: blocks of 1000 slots, enlarged for
  large datasets to at most 4096 blocks, 200 replicates.
- For the quantities of the order control, the spread of the control over the
  permutations is added in quadrature.
- **Self-test** with random labels: in the study (section 15.2) and in
  [test_succession.py](../tests/test_succession.py) the z values of the cells and of the direction
  differences have mean ≈ 0 and spread ≈ 1. The cells are, if anything,
  somewhat conservative (spread 0.84 on independent synthetic events).

**Direction difference and bookkeeping.** In a sequence of events every class
is entered as often as it is left, except for the two ends of the sequence.
- With two classes, N(A → B) = N(B → A) therefore holds up to ±1.
- With more classes, N(A → B) − N(B → A) can only reflect a cycle over three or
  more classes (e.g. X → A → B → X with X = multiple or unranged event). This
  cannot be attributed to a single pair.
- The order is therefore read only from quantities of the pair: from the
  **direction difference** (A → B) − (B → A) of pulse gap, P(next pulse) and
  detector distance, with its error.

**Baseline.** The same quantities, combined over all cells and against the
same controls, give the baseline of successive events independent of the
species.
- **Detector distance:** successive events land much closer together than a
  partner from the neighborhood when evaporation proceeds in local bursts; the
  study of the pulse gap (study not yet published) tested for such bursts with runs of events in
  consecutive pulses against a random order.
- **Pulse gap:** pairs of single events have longer pulse gaps than random
  slots when multiple events are quickly followed by an event.
- **Reading:** every cell carries this baseline. It is to be read against it
  and against its neighbors (row, column, opposite direction), not against
  zero.

**An example of a reading.** In a binary alloy all four pairs A → B, B → A, A → A and B → B can
lie far above the partner control in P(< 2 mm): that is the baseline. A cell that stands out
beyond it, with a large direction difference (A → B against B → A) and a shorter pulse gap, says
that B preferentially follows A at the same place on the detector. Check that it holds in every
class of the pulse gap before reading more into it.

**View "Succession".** How to use the tab and its settings are in
[How to use it](#succession-how) and [Settings](#succession-settings); in short: row = predecessor,
column = successor. What is shown
is the excess over the respective control or its z, on request the direction
difference; cells with fewer than 200 pairs stay gray. The color scale is
diverging and lies **symmetrically around the baseline** of the chosen
quantity, not around zero: because almost every cell carries the baseline, a
scale around zero would show the whole matrix in one color, and the cell that
stands out would be lost in it. For z and for the direction difference the
center is at 0 (the direction difference has no baseline, z is already
related to the error). Thin lines separate the cells, a frame surrounds the
matrix, and the displayed value is in the cell (rounding as in the detail
panel, one decimal place for z, black or white depending on the cell color)
as long as the cell is large enough for it; otherwise the text is omitted, it
is not shrunk. Settings of the calculation: minimum number of single events
per class (default 5000), number of permutations (default 3, at least 2);
block size 1000, window ±500, 200 bootstrap replicates and the seed are
fixed. A fixed detail panel to the right of the matrix and color bar (below
it in a narrow window) shows, instead of a tooltip, the numbers of the cell
under the mouse: the pairs, a table of all five quantities (value, control,
excess ± error, z; the chosen quantity is highlighted), the same for the
opposite direction and the direction difference ± error. A click on a cell
holds it (double frame in the image), a click on the same cell or beside the
matrix releases it. The panel always has the same size, the matrix does not
jump. The plot area is square as in the Saxey plot. The calculation runs from
the first showing of the tab, not when the dataset is loaded; a change of the
species selection or of the range file while the tab is hidden is calculated
at the next showing. Deselected species count as unranged (not as ambiguous). Results are cached
per dataset; quantity, excess/z, direction difference, color scale and theme
trigger no calculation. On the largest datasets the default calculation takes
under a minute.

**What the matrix does not say.**
- **No direction from counts.** More transitions A → B than B → A are
  bookkeeping or a cycle over further classes, not a finding about the pair.
- **Proximity only against the baseline.** That two species land close
  together one after the other holds for almost all pairs. Only the deviation
  from baseline, row, column and opposite direction is a finding.
- **The pulse gap is not an energy.** It measures the time to the next
  *registered* event, not a "price" of evaporation (the study of the pulse gap,
  study not yet published, compared the gap before and after events by the number of atoms of the
  ion, against a shuffled null).
- **"Same place" means the detector, not the lattice site.** 2 mm on the
  detector is no atomic distance, and projection errors at poles and zone
  lines shift locations.
- **Cause and common sequence are not separated.** The matrix does not show
  whether A triggers the B or whether both are steps of a common local
  sequence.
- **Comparisons between instruments.** The observed multiplicity depends on
  the detection efficiency ([Comparability between instruments](#multiplicity-comparability)), and with it which events are single
  events. Matrices from instruments of different efficiency are not directly
  comparable.

**Run time and memory** (default settings, in addition to the loaded data): seconds and a few
hundred megabytes on small datasets, under a minute and about a gigabyte on the largest; the variant
with all events takes several times as long.

The variant with all events forms, in the data and in every control run, every
ion pair of every slot. On large datasets it should therefore be calculated
only on request and must remain cancelable.

**Validation.** There is no reference implementation elsewhere. It is checked
on two things:
- **synthetic data:** null test, implanted effect of known size, bookkeeping;
- **the study** (study not yet published): a measured dataset cell by cell (a test on measured data, not published with the program).

<a id="succession-export"></a>

### Export

- **Export plot…** (the button in the matrix's top right corner, or right click on the matrix): the
  matrix with its color bar as PNG, SVG or PDF, the plot area square; the frame of a held cell is not
  part of it ([Exporting plots](#getting-started-export)). The file records every setting of the row
  (quantity, show, direction difference, min. single events, permutations, all events), the fixed
  ones (minimum pairs per cell 200, window 500, block 1000, partner window 500, 200 bootstrap samples,
  seed 0) and the color scale with its center and range.
- **Export data…** (same menus): the matrix as CSV, one row per cell (`x_low`, `x_high`, `y_low`,
  `y_high`, the classes `x_label` (successor) and `y_label` (predecessor), and `value`, what the cells
  show, e.g. "P(< 2 mm): excess"). A gray cell is an empty field ([Exporting the data](#export-data)).
- The numbers of the field (control, error, z, the reverse order) are not part of the export; choose
  **Show** = z for the z values, and the direction difference for the order.

<a id="field"></a>

## 12. Field

<a id="field-what"></a>

### What it shows

The electric field at the specimen's surface, estimated from how often an element evaporates in
two neighboring charge states: the **charge state ratio** CSR = N(higher) / N(lower) rises steeply
with the field, and [Tegg et al. (2024)](#ref-tegg-2024) convert it into V/nm, separately for every element and pair of
charge states ([method](#field-ratio)). Atomic ions only. The tab shows

- the **pairs** the range file offers: every element that has ranges in two neighboring charge
  states, with the isotopes to count, the ions in both peaks and the overlaps that could falsify
  the count;
- the **results** of the ticked pairs: CSR, log₁₀ CSR and the field, each with its error over events
  ([why](#statistics-events)); a value of one pair is never averaged with another's, since different
  elements give different fields from the same volume;
- the **detector map** of one pair: the field in bins of the detector, in sections of the
  measurement, or on the pixels of a top or side view of the reconstruction;
- the **course**: the field along the measurement, at the depth of each section;
- the **spectra** around both peaks of the pair, with the ranges and, with a background, the
  sidebands.

A line above the display repeats the caveat of every value here: the field rests on Kingham's model,
within about ±15 % of experiment, strictly for metals ([limits](#field-limits)).

<img src="user_guide/img/field_overview_light.png" width="922" alt="The Field tab: the settings row and its three groups, the caveat, the pair table with Al ++/+ ticked, the results table, the detector map with a higher field in the middle and the course of the field rising with the depth.">

*The Field tab on the structured synthetic dataset ([Screenshots](#appendix-screenshots)): the share of
Al²⁺ falls from the middle of the detector to its rim and rises with the depth, so the map is warm in
the middle and the course rises.*


<a id="field-how"></a>

### How to use it

1. Load a dataset with its range file ([Loading data](#getting-started-loading)) and open the tab
   **Field**. Without a range file the tab says so: the charge states come from the ranges. The
   tab first detects the pairs the range file offers, then computes the ticked ones; the status
   bar shows a spinner meanwhile.
2. Check the **pair table**. A pair without a warning and with at least 100 ions in its smaller peak
   is ticked at the start. Tick or untick pairs, and choose the isotopes of a pair in its row: both
   peaks always use the same ones. A warning triangle means another ion can lie on a peak; choose
   an isotope without it, or untick the pair.
3. Read the **results table**: one row per ticked pair.
4. Choose under **Pair** the pair whose map, course and spectra are shown, and under **Show** the
   field or log₁₀ CSR (which needs no model).
5. Look at the **spectra**: each range must sit on its own peak. If a background lies under the
   peaks, open the group **Background**, switch it on and set the sidebands so that they lie on
   background only ([Background from sidebands](#field-sidebands)).
6. Use **Events** to count only single or only multiple events, and the slider under the map to step
   through the sections of the measurement. The group **Map and course** switches the map to a top or
   side view of the reconstruction.
7. Export a plot or its data with the button in its top right corner or a right click
   ([Export](#field-export)).

What each part of the tab does in detail, from the pair table to the spectrum:
[The parts of the tab in detail](#field-parts).

<a id="field-settings"></a>

### Settings

"Remembered" means the program restores the value the next time the tab opens, for every dataset
([Remembered settings](#getting-started-remembered)); **Reset to defaults** sets every remembered
setting of this tab back to its default. The settings changed most often stand in the row at the
top; the others sit in three collapsible groups below it, **Charge states**, **Background** and
**Map and course**, whose header line sums up their values ([Settings groups](#getting-started-settings-groups)).
Number fields take a point as the decimal separator. The ticked pairs, their isotopes, the pair and
the section shown and the color range depend on the range file and the dataset and are not
remembered.

| Setting | Default | Remembered | What it does |
|---|---|---|---|
| **Events** | All ions | yes | Which events the ratio is counted in: *All ions*, *Singles only* (one ion per pulse) or *Multiples only*. The ratio can be higher in multiple events. The spectra always show all ions. |
| **Show** | Field (V/nm) | yes | The quantity of the course and the map: the field, or log₁₀ CSR, which needs no model and no coefficients. Recomputes nothing. |
| **Pair** | the pair with the most ions in its smaller peak | no | The ticked pair whose map, course and spectra are shown. |
| **Tolerance** (*Charge states*) | 0.10 Da | yes | How far the bounds of a range are widened to find its charge state where it holds no isotope of its element at any charge (a slightly shifted mass calibration). Such a match is marked "by tolerance" (≈). 0: the ranges as they are. A range with a match of its own is never changed by it. Range 0 to 2 Da. Another value detects the pairs again. |
| **Exclude events with several ions of this element** (*Charge states*) | off | yes | Leaves out the events that hold more than one ion of the element of a ticked pair (any charge or isotope): the charge states of one element in one event are not independent. |
| **Background** (*Background*) | off | yes | Subtracts a background under every range, estimated from two sidebands beside it ([method](#field-sidebands)); its error enters the errors. When on, a line above the display lists what else may lie in the sidebands. |
| **Higher peak, sideband width** (*Background*) | range width | yes | Width of each sideband of the peak of the higher charge state. *range width*: as wide as the range it belongs to. Range 0 to 20 Da. |
| **Higher peak, gap** (*Background*, the field "gap" after it) | 0.300 Da | yes | Distance between the higher charge state's range and its sidebands. A strong peak's own tail can reach far beyond its range, and a sideband on it subtracts too much: give that peak more distance. Range 0 to 20 Da. |
| **Lower peak, sideband width** (*Background*) | range width | yes | The same for the peak of the lower charge state. |
| **Lower peak, gap** (*Background*, the field "gap" after it) | 0.300 Da | yes | The same for the peak of the lower charge state. |
| **Map colors** (*Map and course*) | RdBu_r in the light theme, berlin in the dark one | yes, once chosen | The color scale of the map. The first group is diverging, symmetric about the field of the whole measurement; the second sequential (viridis, …), from the lowest to the highest value shown. Until a scale is chosen it follows the theme. |
| **View** (*Map and course*) | Detector | yes | *Detector*: the map in detector coordinates (mm), in sections of the measurement. *Top (x–y)* and *Side*: the map on a projection of the reconstruction, over the whole measurement ([Projections](#volume-3d-projections)). |
| **θ** (*Map and course*) | 0.0° | yes | Only for *Side*: the angle of the side view about the z axis, 0° the x–z plane, 90° the y–z plane; the buttons **0°** and **90°** set them. Range 0 to 180°. Each step computes the map again; a computation running is canceled. |
| **Map bin** (*Map and course*) | 8.0 mm | yes | Size of the square bins of the detector map. A bin needs 100 ions in both peaks together, so a rare charge state needs large bins. Range 0.5 to 40 mm. Only for *Detector*. |
| **Pixel** (*Map and course*) | 5.00 nm | yes | Size of the square pixels of the top and side views, the pixels of the 3D volume tab's 2D map of the same size. A pixel needs 100 ions in both peaks together, summed along the line of sight. Range 0.1 to 100 nm. Only for *Top* and *Side*. |
| **Map sections** (*Map and course*) | 1 | yes | Number of sections of equal numbers of events the detector map is made in; the slider below the map picks one. 1: the whole measurement. Range 1 to 50. |
| **Course sections** (*Map and course*) | 20 | yes | Number of sections of equal numbers of events of the course. A section needs 100 ions in both peaks together for a value. Range 2 to 200. |
| **Color min**, **max** / **Color ±** (*Map and course*) | auto | no | The ends of the map's color scale, or its half-width about the field of the whole measurement for a diverging scale. *auto*: the range that holds 99 % of the bins. The handles of the color bar set the same ends. |
| **Use** and **Isotopes** (pair table) | ticked without a warning and with at least 100 ions in the smaller peak; the isotopes with the fewest overlaps | no | Which pairs are computed and on which isotopes; numerator and denominator always use the same isotopes. |

Fixed, without a control: at least 100 ions in both peaks together for a value (`MIN_COUNTS`), at
least one ion of the higher charge state (else an upper bound), and 95 % for the upper bounds.

<a id="field-reading"></a>

### Reading the result

**The pair table** ("Charge state pairs offered by the range file"):

| Column | Meaning |
|---|---|
| Use | Tick to compute the pair. |
| Element, Pair | The element and its two charge states ("++/+" for 2+ over 1+). |
| Isotopes | The isotopes counted, one box each; the proposal is the isotope with the fewest overlaps. |
| Higher peak (ions), Lower peak (ions) | Ions in the ranges of the higher (n+1) and the lower charge state (n) on the chosen isotopes. |
| Notes | A warning triangle: an overlap that falsifies the count — another ion of the range file, an isobar, or a dimer whose composition is a species of the range file. A blue "i": a possible but negligible overlap (every other doubly charged dimer, for example Al₂²⁺ on ²⁷Al⁺). A blue "≈": a range found only within the tolerance. The tooltip lists every overlap with its kind and share. |

**The results table** ("Results"; the line above it names the event selection and the background):

| Column | Meaning |
|---|---|
| Pair, Isotopes | The pair and the isotopes it was computed on. |
| Higher peak, Lower peak | The counts of both peaks, after the event selection. |
| CSR | The charge state ratio ± its error over events; the Poisson error is in the tooltip. |
| log₁₀ CSR | Its decimal logarithm ± error. |
| Field (V/nm) | The field ± error. |

A value that does not exist is shown as what it is: "< …" is an **upper bound** (the higher charge
state has too few ions for a value; the tooltip gives the level), "n/a" a ratio outside
10⁻⁴ … 10⁴, where the field model does not hold, "No ion left" a pair whose ions the event
selection removes. The errors are statistical; the model's uncertainty of about ±15 % is far larger
([Limits](#field-limits)), so compare fields of the same element rather than reading their absolute
values.

**The detector map** (top left). The field per bin, colored by default about the value of the whole
measurement: above it one color, below it the other. A bin with only an **upper bound** is hatched,
a bin with ions but **too few** (fewer than 100 in both peaks) is light gray, a bin whose ratio lies
**outside the field model** is mid gray with a dash (with log₁₀ CSR shown it is colored), and a bin
without any ion is not drawn. Rest the mouse on a bin: the line under the map gives its position,
the counts of both peaks and its value with errors, or its bound, or why it is empty. With more than
one section the slider picks the section; the text beside it names the section, its share of the
events and the depth range of its ions (from the 0.1 % to the 99.9 % quantile, so a few stray ions
do not stretch it). With *Top* or *Side* the map is drawn on equal scales and the line names the
projection; a map in which no pixel reaches 100 ions says so and suggests a larger pixel size.

**The course** (top right). The field of each section of the measurement, drawn at the mean depth of
its ions below the top of the reconstruction, with error bars; upper bounds are triangles. The names
of the pairs stand above the plot, each in its color.

**The spectra** (bottom). The peaks of the pair shown, the higher charge state left, the lower right,
on a linear scale, the ranges in blue and, with a background, the sidebands in orange; the spectrum
is counted 2 Da beyond the ranges, so it can be zoomed out to the surroundings of the peaks. Check
that every range sits on its own peak and that no sideband lies on a neighboring peak or a tail —
the sideband check above the display finds other ranges and ions in the sidebands, but not a
peak's own tail.

**Courses of several pairs.** Every ticked pair has its own curve in the course, in its own color;
the map and the spectra show one pair at a time.

<a id="field-method"></a>

### Method details

Computational core without a view: `lime_apt.analysis.charge_states`
(detection of the charge states and pairs) and `lime_apt.analysis.field`
(ratio, field, error, map). The basis is [Tegg et al. (2024)](#ref-tegg-2024).

<a id="field-parts"></a>

#### The parts of the tab in detail

The view calculates nothing itself; it calls `charge_state_pairs`,
`field_map_plan` / `field_projection_map_plan` with `compute_field_maps`
(the `field_map` of the whole measurement, the course and the map in one pass,
[The field: computing on threads, in one pass](#architecture-field-threads)) and `sideband_conflicts` (calculation in two worker threads,
cancelable via the status bar, results cached per setting).

- **Pair table.** All detected pairs with element, pair, isotopes, the counts
  of both peaks and the flags. A warning triangle stands for another ion of
  the range file (a), an isobar (c) or a doubly charged dimer (b) whose
  composition occurs in the range file as a species (FeNi²⁺ if the range
  file has FeNi; Ni₂²⁺ if it has Ni₂) and whose isotopic composition is not
  negligible: the file then says that such ions exist. Negligible means a
  share of its species below 10⁻³, the same value that `sideband_conflicts`
  takes as its default (the view reads it from its signature,
  `NEGLIGIBLE_ABUNDANCE`). A blue symbol is a hint: every other doubly
  charged dimer, for example $^{58}\mathrm{Ni}_2^{2+}$ on
  $^{58}\mathrm{Ni}^{+}$ (every element has it on the 1+ of its own
  isotope), and "by tolerance" (≈). Next to the symbols stands a short text,
  e.g. "Ni₂²⁺ on ⁵⁸Ni⁺" (warnings first, at most two entries, then "+N
  more", then "by tolerance"); the tooltip lists everything with kind
  (a)/(b)/(c), ion and share. One checkbox per pair; pairs are preselected
  whose proposed isotopes have no warning (hints do not count) and at least
  100 ions in the smaller peak (constant `MIN_IONS_TO_TICK`, not a setting);
  ticking and deselecting is freely possible at any time. A trace element with
  fewer than 100 ions in its smaller peak is not ticked; an element whose
  dimer is a species of the range file carries a warning on the 1+ isotope the
  dimer lies on (e.g. "Ni₂²⁺ on ⁵⁸Ni⁺" if the file lists Ni₂) and is not
  ticked; a mixed dimer of two isotopes of another species on one of its
  isotopes, with a share of the order of 10⁻⁴, is a hint. Choosing a further isotope
  for an element can add the overlaps of that isotope.
- **Isotopes per pair.** Proposal: the isotopes with the *fewest* overlapping
  ions on their ranges; if there is an isotope with no overlap at all, it is
  that one. This is a proposal from
  the range file alone; what lies on a peak is shown by the spectrum. The
  choice is made per isotope; a range with a non-chosen isotope drops out, as
  does an isotope that is then missing from one of the two states.
- **Events.** All ions, only single events, only multiple events; optionally
  without events with several ions of the element of the pair (ions of the
  element's monatomic species, any charge, any isotope). The computational
  core has no filter for this: an excluded ion gets the detector coordinate NaN
  and then lies in no bin. The grid of the map arises from the retained ions;
  its bins lie on multiples of the bin size, so that only the extent can
  change slightly. The spectrum always shows all ions.
- **Background.** Width and distance of the sidebands, separately for the peak
  of the higher and that of the lower charge state (the per-range setting of
  the computational core): the tail of a strong peak reaches further than that
  of a weak one, so a strong peak's sidebands may need a larger distance than a weak
  peak's of the same element. On
  switching on, the sideband check appears visibly above the display: yellow
  with the conflicts, otherwise a hint that the tail of the own peak is not
  checked. The check is part of the calculation and appears with the result,
  so for a large range file after a few seconds. Without background the
  result says "without background subtraction".
- **Result table.** Per pair CSR, $\log_{10}\mathrm{CSR}$ and F with the error
  over events; the Poisson error is in the tooltip. Never averaged over pairs
  or elements. A value that does not exist is a bound ("< …", tooltip with
  level) or "n/a" (CSR outside the validity range).
- **Course.** The field or $\log_{10}\mathrm{CSR}$ along the measurement, in
  sections of equal event count, with error bars; bounds as triangles.
- **Detector map.** Bins in mm, sections of the measurement with a slider. The
  depth range named beside the slider runs from the 0.1 % to the 99.9 %
  quantile of the depths of the section's ions (from a histogram of 65 536
  bins per section, so to its full range over that number), so a few stray
  ions far from the rest do not stretch it; they still belong to the section
  and count for its mean depth. The
  color scale is symmetric around the value of the whole measurement (a bin
  stands out if it deviates from it). Bins with ions but fewer than the minimum have the faint gray
  `few_ions_cell`, bins without any ion are not drawn (the background of the plot, white in the
  light theme and in the export), bound bins are hatched with ×, the value of the bound is in the
  tooltip and in the line under the map. A bin with a ratio but no field -- the ratio lies outside
  $10^{-4} \le \mathrm{CSR} \le 10^{4}$, where equation 14 holds, or the pair has no
  coefficients -- is mid gray (`outside_model_cell`, set well apart from `few_ions_cell` and the
  background in both themes) with a dash across it (`outside_model_mark`), and its tooltip gives
  its CSR and log₁₀ CSR and says which of the two it is; the tooltip of a bin with too few ions
  says that. With log₁₀ CSR shown such a bin has a value and is colored. The bin is empty in
  the CSV. Map and spectrum apply to the pair
  chosen in "Pair".
- **Spectrum** around both charge states of the pair, with the ranges and,
  with background switched on, the sidebands: here one sees whether a
  sideband lies on a peak or tail.
- **Fixed parameters:** minimum count 100 (both peaks together) and confidence
  95 % of the bounds, as in the computational core; "Min. counts" is not
  adjustable. The caveat (Kingham model, ±15 %, metals, element dependent,
  atomic ions only, DOI) appears once, as a text line always visible above the
  display; the explanation band does not repeat it. On opening, map and
  spectrum show the pair with the most ions in the smaller peak.

<a id="field-ratio"></a>

#### Ratio and field

The charge state ratio of an element is the quotient of the counts in the
higher and in the lower of two neighboring charge states (eq. 13 in [Tegg et al.](#ref-tegg-2024)):

$$\mathrm{CSR} = \frac{C_{n+1}}{C_n}$$

From it follows the field with their approximation of the post-ionization
curves after Kingham (eq. 14):

$$F = a \cdot \left(1 - \frac{b}{\mathrm{CSR}^{0.3} + b + 0.256}\right) \quad \text{in V/nm}$$

with $a$ and $b$ per element and charge pair. The coefficients come unchanged
from the file `F(CSR)_parameters.csv` of the supplementary data (in the
package under `lime_apt/tables/tegg2024/`, with source, license CC BY 4.0 and
checksum in `SOURCE.md`); the entry "C (graphite)" applies as C.

The approximation holds for $10^{-4} \le \mathrm{CSR} \le 10^{4}$. Outside,
and at $\mathrm{CSR} = 0$ or infinite, the field is NaN and never a number:
eq. 14 itself returns values there (for Al at $\mathrm{CSR} = 0$ about
16.1 V/nm) that mean nothing.

<a id="field-error"></a>

#### Error

Two errors stand side by side. The **Poisson error** after eq. 19 of [Tegg et al.](#ref-tegg-2024) considers only the counting statistics:

$$\frac{\Delta\mathrm{CSR}}{\mathrm{CSR}} = \sqrt{\frac{1}{C_{n+1}} + \frac{1}{C_n}}$$

The **error over events** treats the event as an independent unit, like all
fractions in LIME ([Local fractions and composition](#statistics-local)): $\mathrm{CSR}$ is a quotient of two sums over
ions, $Z_i = 1$ for an ion in the higher, $N_i = 1$ for one in the lower
charge state, and its variance is that of the ratio estimator over events. It
differs from the Poisson error when both charge states occur clustered in the
same events.

The error of $\log_{10}\mathrm{CSR}$ is
$\Delta\mathrm{CSR} / (\mathrm{CSR} \cdot \ln 10)$, that of the field follows
from the derivative of eq. 14 (first order):

$$\frac{\mathrm{d}F}{\mathrm{d}\mathrm{CSR}} = \frac{0.3 \cdot a \cdot b \cdot \mathrm{CSR}^{-0.7}}{\left(\mathrm{CSR}^{0.3} + b + 0.256\right)^2}, \qquad \Delta F = \left|\frac{\mathrm{d}F}{\mathrm{d}\mathrm{CSR}}\right| \cdot \Delta\mathrm{CSR}$$

Since $F$ grows only slowly with $\mathrm{CSR}^{0.3}$, the relative error of
the field is much smaller than that of the ratio. Both errors are purely
statistical; the model uncertainty ([Field: limits](#field-limits)) is larger by a multiple.

<a id="field-detection"></a>

#### Detection of the charge states and pairs

For every range of a monatomic species, the element is taken from the range
file and, for every naturally occurring isotope of mass $M$ and every charge
$n = 1 \ldots 4$, it is checked whether $M/n$ lies in the range. Result per
range: isotope(s) and charge, "ambiguous" (the same element in more than one
charge) or nothing. If a range contains no $M/n$ of its element, it is checked
again with boundaries widened by a tolerance (default 0.1 Da); this catches a
slightly shifted mass calibration, which can put a peak and the range drawn around
it a few hundredths of a dalton off its nominal mass. A hit that
comes about only this way is flagged. A range with a hit of its own never
gets hits by tolerance; the tolerance can thus neither make a range ambiguous
nor add isotopes to it. The search for overlaps stays within the range
boundaries themselves. The isotopes come from the table "Atomic Weights and
Isotopic Compositions" of NIST, unchanged in the package under
`lime_apt/tables/nist/` (retrieved on 2026-10-07); naturally occurring means:
isotope fraction given and greater than zero.

From the ranges of the charges $n$ and $n+1$ of an element a pair is formed.
Numerator and denominator use **the same isotopes**: a range that contains an
isotope the other charge state does not cover drops out with this isotope.

Every range of a pair is checked for overlaps and flagged:

- (a) another ion of the range file at the same mass — a species of the range
  file in a charge state that one of its ranges actually contains, in every
  isotopic composition;
- (b) a doubly charged dimer of elements of the range file, for example
  $^{58}\mathrm{Ni}_2^{2+}$ on $^{58}\mathrm{Ni}^{+}$;
- (c) an isobar, the isotope of equal weight of another element of the range
  file in the same charge, for example $^{58}\mathrm{Fe}^{+}$ on
  $^{58}\mathrm{Ni}^{+}$.

Every flag carries the natural fraction of the overlapping isotopic
composition. The homonuclear dimer of an isotope in charge 2+ always lies
exactly on its 1+; every ++/+ pair is therefore flagged. Whether an
overlapping ion is actually present is shown only by the mass spectrum, for
example the mixed dimer ${}^{63}\mathrm{Cu}{}^{65}\mathrm{Cu}^{2+}$ at
64 Da, where no $\mathrm{Cu}^{+}$ lies, or dimers with an odd mass sum at
half masses.

The function proposes and does not decide: the counting functions accept every
pair, including one formed by hand, so that a dialog can later override the
selection.

<a id="field-per-bin"></a>

#### Field per bin and per ion

The bins arise from detector x, detector y (bin size in mm) and the ion
sequence, not from reconstructed coordinates. The ion sequence is cut into
parts of equal size by events, so that an event never falls into two
successive sections.

A bin counts if **both peaks together** reach a minimum count (default 100);
otherwise ratio, field and error are NaN. A counting bin gets a value if the
higher charge state (the numerator) has at least `min_numerator` ions (default
1). Otherwise it gets an **upper bound** and is flagged as a bound: the exact
one-sided Poisson upper limit $\mu$ of the numerator count $k$ at the level
$1-\alpha$,

$$P(N \le k \mid \mu) = \alpha, \qquad \mathrm{CSR}_{\max} = \frac{\mu}{C_n},$$

and $F_{\max} = F(\mathrm{CSR}_{\max})$, since $F$ grows with the CSR
($F_{\max}$ is NaN if $\mathrm{CSR}_{\max}$ lies outside
$10^{-4} \ldots 10^{4}$). Default 95 %, so 3.0 ions for $k = 0$: an upper
bound is read as "the value lies below"; at the 1-σ level of the error bars
(84 %) every sixth bin of a map would lie above its bound.

Why the threshold is on the sum: a threshold on the smaller peak — for a rare
higher charge state the numerator — lets a low-count bin through only if its
numerator happens to be high. The values of weak bins then come out too high,
and the map shows a trend with the count rate that does not exist. Measured on
synthetic data with a spatially constant CSR = 0.1 (1600 bins, 700–3000 ions
per bin): the mean of the bins below 1400 ions lies, with the old threshold,
by z = 6.1 ± 0.9 above that of the stronger bins (20 seeds), with the new one
by z = −0.3 ± 0.8. The sum does not depend on how the ions are distributed
over the two peaks. For the same reason `min_numerator` is small: every higher
threshold on the numerator brings the selection back. For a rare charge state
(e.g. a weak 3+ state) many bins are therefore bounds instead of values.

Every ion receives the value of its bin: $\log_{10}\mathrm{CSR}$ and $F$, each
with the error over events; in a bin with a bound, NaN. The calculation is
done block-wise over whole events and can be canceled.

<a id="field-sidebands"></a>

#### Background from sidebands

Optionally (default off) a local background is subtracted under every range of
a pair, estimated from two sidebands of width $w$ at distance $g$ to the left
and right of the range $[l, u]$: $[l-g-w, l-g)$ and $(u+g, u+g+w]$, open
toward the range. Width (otherwise that of the range) and distance are
adjustable, also per range – next to a strong peak whose own tail extends
beyond the range, the sideband needs distance. The background in the range is
the mean density of both bands times the range width; every ion in a sideband
counts with the weight $-(u-l)/(2w)$. Net, the counts are

$$N_{n} = C_{n} - B_{n}, \qquad \mathrm{CSR} = \frac{N_{n+1}}{N_{n}}.$$

The error of the estimate enters both errors: the event error, because the
sideband ions enter the event sums with their weight, and the Poisson error
via

$$\frac{\Delta\mathrm{CSR}}{\mathrm{CSR}} = \sqrt{\frac{V_{n+1}}{N_{n+1}^2} + \frac{V_{n}}{N_{n}^2}}, \qquad V = C + \sum_{\text{sideband}} w_i^2 .$$

As in [Field per bin and per ion](#field-per-bin), the gross counts decide whether a bin counts and gets a value; for
a value both net counts must be positive, otherwise the bin is a bound. This
takes the gross numerator and thus overestimates the bound (conservatively).

The estimate is only good if the sidebands contain background and nothing
else. `sideband_conflicts` reports sidebands that intersect a range of the
range file or in which an ion of the range file or a dimer²⁺ of its elements
can lie. The tail of a peak, including the own one, it does not find; only the
spectrum shows that. Without background the result is bit-identical to that
before the option was introduced (checked on all pairs of the measured datasets of a study,
study not yet published: global, per subsequent section, single/multiple, map).

<a id="field-projection"></a>

#### Field per pixel of a projection

`field_projection_map` is `charge_state_ratio` ([Field: method details](#field-method)) with the pixels of
the projection as bins: the counts C(n+1), C(n) of a pixel are summed along
the line of sight, the ratio is that of the summed counts, and a pixel needs
`MIN_COUNTS` ions in both peaks together; errors over events, upper bounds
and the background as for the detector map. The pixel size is 5 nm by
default: a pixel needs `MIN_COUNTS` ions of one pair, which a single pair
seldom has in a pixel of 2 nm unless it has very many ions. A top or side map in which no pixel reaches `MIN_COUNTS`
says so on the map, advising a larger pixel size. (A pixel that reaches it can
still show no field, where its ratio lies outside the range of the field
model; it is drawn mid gray with a dash, apart from the faint gray of a pixel
with too few ions, [The parts of the tab in detail](#field-parts).) The detector map (the default)
is not a projection of the reconstruction: it bins the hit positions on the
detector (mm), optionally in sections of the measurement, while the top view
bins the reconstructed x and y over the whole measurement, which the
reconstruction scales with the depth.

<a id="field-limits"></a>

#### Limits

- The procedure rests on Kingham's model of post-ionization ([Kingham 1982](#ref-kingham-1982)). It is only through the work of
  [Tegg et al. (2024)](#ref-tegg-2024) that Kingham's curves can be used meaningfully to determine the field from
  charge state ratios. Kingham
  estimates its agreement with the experiment at about ±15 %. The model holds
  strictly for metals. For semiconductors and with laser pulsing (lower field,
  higher temperature at the specimen surface) it is questionable.
- Different elements give different fields in the same volume. A field "of
  the specimen" from one element is the estimate of this element.
- Molecular ions are not covered; there are no coefficients for them.
- Absolute values are model values. Differences — between regions, in the
  course of the measurement, between equally measured datasets with the same
  element — are more reliable.

<a id="field-validation"></a>

#### Validation

There is no reference implementation elsewhere. Eq. 14 is checked
on the example of [Tegg et al.](#ref-tegg-2024): Al ++/+ with
$\mathrm{CSR} = 5.64 \cdot 10^{-2}$ gives 22.65 V/nm (paper: 22.7). The
counts, both errors, the bins and the values per ion are tested on synthetic
data with results calculated by hand. A comparison with an independently
evaluated real dataset is outstanding.

<a id="field-export"></a>

### Export

- **Export plot…** (the button in a plot's top right corner, or a right click on the plot): the
  course ("Field course"), the map ("Field map", the detector map or a top or side view alike) and
  both spectra, each on its own, as PNG, SVG or PDF
  ([Exporting plots](#getting-started-export)). The parameters record the settings the result on
  display was computed with — not the controls, which may already show the next choice: the
  tolerance, the pairs with their element, lower charge, isotopes and range bounds in Da, the event
  selection, the background with its four sideband settings, the map's view (with θ) and bin or
  pixel size, the sections, the minimum of 100 ions and the confidence of the bounds. The map adds
  the pair and color scale shown and the section ("section shown"); the spectra say that they show
  all ions. The detector map is exported square, a top or side map on equal scales; the names of the
  pairs above the course become the title of its export.
- **Export data…** (same menus): the plot's data as CSV, standard or "CSV for Excel (German
  locale)" ([Exporting the data](#export-data)). The course: one row per section, its depth
  (`x [nm]`), the value, `is upper bound` (`true` where the point is a bound) and `error`; with several
  pairs in long format, `series` naming the pair. The map: one row per bin with its edges (mm on the
  detector, nm on a projection) and `value`; a bin without a value (too few ions, outside the model)
  is an empty field, and the column `upper bound [V/nm]` holds the bound of a hatched bin. The spectra: the
  bin edges (`x_low [Da]`, `x_high [Da]`) and the counts `y`.
- The pair table and the results table have no export of their own; Ctrl+C or a right click copies
  their cells as text ([Copying tables](#getting-started-copy-tables)).

<a id="interface"></a>

## 13. Interface

<a id="interface-what"></a>

### What it shows

Where an interface lies in the reconstruction, and how a quantity changes across it. A **field** —
the local PME or the concentration of a target species, on a grid of cubic voxels and smoothed —
decides where the interface is: the surface at which the field crosses a **threshold**. A
**proxigram** then shows quantities, chosen apart from the field, over the signed distance to that
surface: the local PME, the concentration of ranged ions and the atomic composition of elements, any
number at once. The usual question of this program: define the interface chemically (a
concentration) and look at the PME across it, next to the composition.

The tab has two modes:

- **Plane**: one plane is fitted through the points where the field crosses the threshold, and the
  proxigram is taken normal to it — for one flat phase or grain boundary. The panel beside the 3D
  image gives the plane and how well it fits.
- **Isosurface**: the surface at the threshold itself, split into connected **features** (regions
  above, or below, the threshold), listed in a table; the proxigram runs over the distance to the
  surface of the features selected — for clusters, precipitates, diffuse regions or several
  boundaries.

The 3D image shows the field as a semi-transparent volume, with the plane or the surfaces of the
features in it; the proxigram stands beside it, with error bars over events
([why](#statistics-events)): the local PME in an upper plot, ions and elements in at.% in a lower
one, sharing the distance axis.

In either mode, **Profile: Cylinder ROI (manual)** replaces the proxigram by a profile along a
cylinder you place in the 3D image: the same quantities over the position along the cylinder's axis,
with markers where the axis crosses the isosurface ([Cylinder ROI](#interface-cylinder)).

<img src="user_guide/img/interface_plane_light.png" width="922" alt="The Interface tab in the plane mode: the Co concentration as a volume with the fitted plane at its boundary and an arrow along its normal, the color bar, the proxigram across the plane with the local PME above and the Co ions and Al atoms in at.% below, and the summary of the plane fit.">

*Plane mode on the structured synthetic dataset ([Screenshots](#appendix-screenshots)): the Co
concentration (target species Co, threshold 0.3) has a flat boundary; the plane lies on it, its
normal points to the side of higher concentration, and the proxigram shows the local PME, which
steps across the boundary, above the concentration of the Co ions and the atomic composition of Al
(Proxigram quantities: Local PME, Co, Al), which step across it as well.*

<img src="user_guide/img/interface_isosurface_light.png" width="922" alt="The Interface tab in the isosurface mode: two spherical features of higher local PME in the volume, the proxigram over the distance to their surface rising from about 0.25 outside to about 0.6 inside, and the feature table with two rows.">

*Isosurface mode on the same dataset (field local PME, threshold 0.45): the two spheres of higher
PME are two features, both selected; the proxigram over the distance to their surface steps from the
PME outside to the PME inside at 0. Both are marked "cut": the margin to the specimen's surface
leaves out the voxels near the faces of the block, and the spheres come close to them.*


<a id="interface-how"></a>

### How to use it

1. Load a dataset ([Loading data](#getting-started-loading)) — with a range file if the interface
   is to be defined by a concentration — and open the tab **Interface**. It computes when it is
   shown for the first time, at the defaults (plane mode, field local PME, threshold 0.75).
2. Choose the **Field** that defines the interface: *Local PME*, or *Concentration* with its
   **Target species**. Look at the color bar or the line below the image for the range the field
   takes, and set the **Threshold** between the values of the two sides.
3. Choose the **Mode**. In the *plane* mode, check the summary beside the image: the plane must sit
   on the interface (compare it with the volume), its RMS distance must be small against the voxel
   size, and the crossings must concentrate on one axis ([Reading the result](#interface-reading)).
   If the specimen holds more than one interface, open the group **Region** and restrict the
   analysis to a box around one of them. In the *isosurface* mode, select the features in the table
   whose proxigram you want.
4. Choose the **Proxigram quantities** (group **Proxigram**): what is measured across the
   interface, independently of the field — check *Local PME*, ions and elements in the menu, as many
   as you like. For a profile along a direction of your own instead, set **Profile**
   to *Cylinder ROI (manual)* and place the cylinder ([Cylinder ROI](#interface-cylinder)).
5. Turn the 3D image with the mouse: drag to rotate, drag with the right or middle button to pan, the
   wheel zooms ([Working with plots](#getting-started-plots)); **Reset view** returns to the first
   view.
6. Export the 3D image, the proxigram or its data with the button in a plot's top right corner; in
   the isosurface mode the feature table and the surface with **Export table…** and **Export
   surface…** ([Export](#interface-export)).

A change of the field, the voxel size, the region or the target species of a concentration field
counts the ions into the voxels again; the minimum occupancy, the smoothing and the threshold reuse
those counts; the proxigram's quantities, bins and range compute only the proxigram again; display
settings compute nothing.

<a id="interface-settings"></a>

### Settings

"Remembered" means the program restores the value the next time the tab opens, for every dataset
([Remembered settings](#getting-started-remembered)); **Reset to defaults** sets every remembered
setting of this tab back to its default. The settings changed most often stand in the row at the
top; the others sit in collapsible groups below it — **Grid and smoothing**, **Region**,
**Proxigram**, with the cylinder ROI only **Cylinder ROI**, **Display** and, in the isosurface mode
only, **Isosurface options** ([Settings groups](#getting-started-settings-groups)). The target
species, the region's bounds, the selection of features and the camera depend on the dataset and
are not remembered. The cylinder is: its center, radius and length start from the dataset (their
default), and a remembered center that lies outside the next dataset's box goes back to the start
for that dataset and stays remembered.

| Setting | Default | Remembered | What it does |
|---|---|---|---|
| **Mode** | Plane | yes | *Plane*: one plane through the points where the field crosses the threshold, the proxigram normal to it. *Isosurface*: the surface at the threshold, split into features, the proxigram over the distance to the surface of the selected ones. Switching counts nothing again. |
| **Profile** | Isosurface proxigram | yes | What the profile beside the 3D image is taken along. *Isosurface proxigram*: across the interface the mode finds, as described here. *Cylinder ROI (manual)*: along the axis of a cylinder you place, only the ions inside it ([Cylinder ROI](#interface-cylinder)); the group **Cylinder ROI** appears, **Maximum distance** is hidden. |
| **Field** | Local PME | yes | What defines where the interface is: *Local PME* (the fraction of ions in multiple events of a voxel) or *Concentration* (the target species' share of the ranged ions of a voxel; needs a range file, else grayed out). |
| **Target species** | the first species of the range file | no | The species of a concentration field; enabled when the field is *Concentration*. The proxigram's ions are chosen in **Proxigram quantities**. |
| **Voxel size** | 2.00 nm | yes | Edge length of the cubic voxels. A warning above the image says when the grid would get very large (slow, much memory, too large for the graphics card). Range 0.05 to 1000 nm. |
| **Threshold** | 0.750 | yes | The field value the surface is taken at. Both fields are fractions from 0 to 1. Range 0 to 1. |
| **Minimum occupancy** (*Grid and smoothing*) | 30 | yes | Ions a voxel needs for its field value to count; voxels with fewer are left out of the volume and the surface. A voxel of few ions can only take a few values (k/n), and the surface would follow those jumps ([why](#interface-why-smooth)). Range 1 to 1 000 000. |
| **Smooth** (*Grid and smoothing*) | on | yes | Gaussian smoothing of the field before the surface is taken: without it, the surface follows the counting noise of the voxels rather than the interface ([why](#interface-why-smooth)). |
| **Smoothing σ, plane mode** (*Grid and smoothing*, the field beside **Smooth**) | 8.00 nm | yes | The width of the smoothing in the plane mode. Range 0.05 to 1000 nm. |
| **Smoothing σ, isosurface mode** (*Grid and smoothing*, the field beside **Smooth**) | 2.00 nm | yes | The width of the smoothing in the isosurface mode, smaller because smoothing moves a curved surface inward by about σ² over its radius ([Isosurface mode](#interface-isosurface-mode)). Range 0.05 to 1000 nm. |
| **Restrict to region** (*Region*) | off | no | Restricts the field, and with it the surface and the plane fit, to a box, drawn as a wire frame; the six fields **x**, **y**, **z** … **to** give its bounds in nm, set from the dataset's extent. For a specimen with several interfaces, or to cut away a badly reconstructed part. The proxigram is not restricted to it, only by **Maximum distance**. |
| **Margin to surface** (*Region*) | 4.0 nm | yes | Voxels this close to the specimen's surface do not count, in both modes (0: all count): the PME of a specimen's outer shell can differ from its inside, which would pull the proxigram's plateau, and in the isosurface mode the surface could wrap the specimen ([method](#interface-proxigram)). Range 0 to 1000 nm. |
| **Proxigram quantities** (*Proxigram*) | Local PME | yes | What the proxigram shows over the distance, independently of the field, any number at once (a menu of check boxes): *Local PME*; ions of the range file, each its concentration among the ranged ions; elements, each its atomic composition, the ions decomposed into their atoms as in the Composition tab ([Element shares](#composition-elements)). Ions and elements are remembered by name; one the range file does not have is not shown. Nothing chosen: the plot says so. |
| **Proxigram bin width** (*Proxigram*) | 0.50 nm | yes | Width of the distance bins; with the cylinder ROI the width of its position bins. Range 0.01 to 1000 nm. |
| **Maximum distance** (*Proxigram*) | 20.0 nm | yes | How far from the plane or surface the proxigram reaches on either side. Not with the cylinder ROI, whose profile spans its length. Range 0.1 to 1 000 000 nm. |
| **Minimum ions per bin** (*Proxigram*) | 100 | yes | Bins with fewer ions are left out of the proxigram, their value and error being unreliable. Only the display changes. Range 1 to 1 000 000. |
| **Center x, y, z** (*Cylinder ROI*) | the middle of the dataset's box | yes | The cylinder's center in nm: position 0 of its profile. Kept within the dataset's box. |
| **Radius** (*Cylinder ROI*) | 0.15 × the narrower side of the box | yes | Only the ions within it from the axis are in the profile. Range 0.1 to 100 000 nm. |
| **Length** (*Cylinder ROI*) | 0.6 × the height of the box (z) | yes | The profile runs from minus to plus half of it. Range 0.1 to 1 000 000 nm. |
| **Axis θ, φ** (*Cylinder ROI*) | 0°, 0° (along +z) | yes | The direction of the axis: polar angle θ from +z (0 to 180°) and azimuth φ from +x towards +y (−180 to 180°, wrapping). φ has no effect along z. The position grows in the axis' direction. |
| **Axis along z**, **Axis along view** (*Cylinder ROI*) | – | – | Turn the axis to +z, or to the direction the 3D image is looked at (into the screen), about the center. |
| **Axis along plane normal** (*Cylinder ROI*) | – | – | Turns the axis to the normal of the fitted plane (towards the higher field), about the center. Grayed out in the isosurface mode, before the plane is computed and when there is none. |
| **Show interface markers** (*Cylinder ROI*) | on | yes | The markers where the axis crosses the isosurface: dashed lines in the profile, rings in the 3D image, and their positions in the export. |
| **Show PME volume** (*Display*) | on | yes | Only in the isosurface mode: whether the volume of the field is drawn behind the surfaces; it can veil them. The plane mode always shows it. |
| **Show direction** (*Display*) | on | yes | Small arrows in the 3D image pointing to the positive side of the proxigram's distance: along the plane's normal, from its center, or a few on the surface of each selected feature, pointing inside. They are part of the exported image. |
| **Opacity** (*Display*) | 10 % | yes | Opacity of each visible voxel. Opacity adds up along the line of sight, so a deep volume looks solid well below 100 %. Range 1 to 100 %. |
| **Color scale** (*Display*) | turbo | yes | The color scale of the volume and its color bar (turbo, viridis, plasma, inferno, magma). |
| **Fix range to 0–1** (*Display*) | on | yes | The color range 0 to 1, so pictures of different datasets compare by eye; unticked, the range of this dataset's field. |
| **Color min**, **max** (*Display*) | auto | no | The ends of the color scale; the handles of the color bar set the same. *auto*: 0 to 1, or the field's range with **Fix range to 0–1** unticked. |
| **Interpolation** (*Display*) | 100 % | yes | From sharp voxel boundaries (0 %) to full interpolation between neighboring voxels (100 %), for the drawing only ([Volume rendering](#volume-3d-rendering)). |
| **Show axes** (*Display*) | on | yes | The axis cross with its labels; unticked, a scale bar instead. |
| **Grid** (*Display*) | off | yes | Gray lines on the three back faces of the volume's box, spaced by the scale bar's length. |
| **Features** (*Isosurface options*) | Above threshold | yes | Which side of the threshold the features are: an enrichment (*Above threshold*) or a depletion (*Below threshold*). The distance is positive inside the selected features either way. |
| **Minimum feature size** (*Isosurface options*) | 10 voxels | yes | Features of fewer voxels are left out: small regions across the threshold are mostly voxel noise. Range 1 to 10⁹ voxels. |
| **Leave out ions at cut edges** (*Isosurface options*) | off | yes | Leaves out of the proxigram the ions whose nearest surface point probably lies on an edge where the surface is cut off (by the specimen's edge, the margin or the region): their distance runs to that edge, not across the surface. |
| **One curve per feature** (*Isosurface options*) | off | yes | Besides the curve of the selection, one curve per selected feature over the distance to its own surface, in the feature's color; for at most six features. |
| **Reset view** | – | – | The camera back to its first view of the dataset. |
| **All** (below the feature table) | – | – | Selects every feature. Click, Ctrl+click or Shift+click in the table select one or several. |

<a id="interface-reading"></a>

### Reading the result

**The 3D image.** The field as a volume, colored by its value; voxels below the minimum occupancy
or within the margin are not drawn. In the plane mode the crossing points are drawn (in the accent
color) and the fitted plane as a translucent square over their extent; in the isosurface mode the
surface of every feature, the selected ones in color, the others gray. The arrows (**Show
direction**) point to where the proxigram's distance is positive. The axis cross is drawn along the
edges of the volume's box (x blue, y yellow, z green).

**The summary of the plane** (plane mode, beside the image):

- *Isosurface points*: the number of crossings and how they split over the grid axes x, y and z. A
  flat interface well resolved puts most crossings on the axis most nearly normal to it; a split
  of about a third each means the field is noise, and the plane means nothing, however small its RMS
  distance ([why](#interface-why-smooth)).
- *Plane centroid* and *Plane normal* in nm; the normal points to the side of the higher field.
- *RMS distance to plane*, also as a multiple of the voxel size. A large ratio says the interface is
  not one flat plane: curved, faceted, or more than one interface in view. Restrict the region, or
  use the isosurface mode.

With fewer than three crossings the line says so and names the range the field takes: choose a
threshold inside it.

**The feature list** (isosurface mode). The line above the table gives the number of features, how
many are cut, and how many of the specimen's voxels count; below 10 % a warning above the image
suggests a lower minimum occupancy or margin, or larger voxels.

| Column | Meaning |
|---|---|
| No. | The feature's number, 1 the largest; a selected feature's number has the color of its surface and curve. |
| Voxels | How many voxels it has. |
| Vol. (nm³) | Its volume: the voxels times the volume of one voxel. |
| Ions | The ions in its voxels. |
| x, y, z | Its centroid in nm, weighted by the ions. |
| Edge | "cut": it touches the edge of the region that counts (the specimen's edge, the margin, the region), and its surface is cut off there. |
| PME inside / conc. inside | Its field value as a whole: all its ions together, not a mean of its voxels. |

A click on a header sorts the table. After a change of settings the features are numbered anew; the
selection follows the features themselves, and a selected feature that has no counterpart any more
is named in the warning line ("1 selected feature no longer found";
[method](#interface-isosurface-mode)).

**The proxigram.** The proxigram quantities over the signed distance, each with its error over
events per bin: the local PME in the upper plot (a fraction), the ions and elements in the lower one
(at.%, with a legend below it; an ion in the color of its species, an element with a square symbol). Each
plot is shown only when one of its quantities is chosen. Bins with fewer than **Minimum ions per
bin** ions are left out — for ions and elements, ranged ions. In the plane mode the axis reads
"distance to plane (+: higher field)": positive on the side where the field is higher, so the axis
does not flip from one computation to the next. In the isosurface mode it reads "distance to surface
(positive inside)", inside the selected features; with **One curve per feature** each feature has a
curve of its own in its color — with one quantity chosen only; with several the plot says so in its
title and shows one curve per quantity. Without a plane or without a selected feature the plot says why in
its title. A step in the proxigram lies where the surface is; the plateaus on either side, away from
it, are the values of the two sides. Read them with the caveats of the method: the smoothing widens
a step and moves a curved surface ([Why smoothing before the plane fit is necessary](#interface-why-smooth),
[Isosurface mode](#interface-isosurface-mode)), and the threshold is a choice that moves the
surface.

Pole and zone lines can appear as columnar features along z through the whole specimen: they come
from how ions are evaporated and detected along crystallographic directions, not from the
specimen's structure.

<a id="interface-cylinder"></a>

### Cylinder ROI

**What it is.** With **Profile: Cylinder ROI (manual)** the profile beside the 3D image is not taken
across the isosurface but along the axis of a cylinder you place: only the ions inside the
cylinder, binned by their position along its axis. The quantities (**Proxigram quantities**), the bin
width (**Proxigram bin width**), **Minimum ions per bin**, the error bars over events and the export are
those of the proxigram — the same computation, with the cylinder as the selection of ions and the
position along the axis in place of the distance to the surface. The field, the isosurface, the
plane or the features are computed as before; they decide the markers, not the profile. The margin
to the surface and the region do not restrict the cylinder's ions: the cylinder is the selection.

**Placing it.** When a dataset is loaded the cylinder stands in the middle of its box, along z, with
a radius and a length that keep it inside. Then:

- **Click** the cylinder to select it: it is drawn thicker, in orange. A **click beside it** or
  **Esc** deselects it.
- **Drag** the selected cylinder to move it parallel to the screen; its depth stays. The center is
  kept within the dataset's box.
- **Ctrl + drag** the selected cylinder to tilt its axis about the center, as on a trackball: a
  sideways drag turns it about the screen's vertical, an up-and-down drag about its horizontal.
- A drag that does not start on the selected cylinder turns the camera as usual; so does a drag on
  a cylinder that is not selected. Right drag and the wheel are the camera's in any case.
- The fields of the group **Cylinder ROI** follow while you drag, and set the same numbers by hand:
  **Center x, y, z**, **Radius**, **Length** and the direction as **Axis θ, φ** — θ the angle from
  +z, φ the azimuth from +x towards +y. **Axis along z** turns the axis to +z; **Axis along view**
  to the direction you look at the 3D image, so that the cylinder is seen end-on; **Axis along plane
  normal** turns it to the *Plane normal* of the summary of the plane (plane mode), so that the
  cylinder crosses a flat interface at right angles. It sets θ and φ once; a new plane does not move
  the cylinder by itself.

The profile is computed when you let go of the mouse, or a moment after the last change of a field —
not on every movement. If a computation is still running, the next one follows once it has stopped.

**Zero and sign.** Position 0 is always the cylinder's center, drawn as a point on the axis; the
position is positive in the direction of the axis, towards the arrowhead. The profile runs from
minus to plus half the length. Moving the cylinder along its axis therefore moves everything in the
profile the other way, while its center stays at 0.

**Which ions are inside.** The cylinder is closed: an ion counts when its distance from the axis is
at most the radius and its position along the axis at most half the length — an ion exactly on the
mantle or on a cap is inside. Both are compared with a tolerance of 10⁻⁹ nm, far below the
resolution of the coordinates in the file, so that rounding does not decide about an ion on the
boundary of a tilted cylinder. The last bin is narrower when the length is not a whole number of bin
widths.

**Interface markers.** Where the cylinder's axis crosses the isosurface within its length, a dashed
vertical line marks the position in the profile, labelled with its value, and a small ring on the
axis marks it in the 3D image. The crossing is found on the field the mode computed, at its
threshold: the field is interpolated along the axis in steps of an eighth of a voxel, and the
position where it crosses the threshold is interpolated between two steps (voxels that do not count
are left out, as in the volume's drawing). In the isosurface mode only crossings of a feature's
surface count — not of regions below **Minimum feature size**. Without an isosurface, or without a
crossing within the length, there are no markers. The markers follow the cylinder at once, and a
new result. **Show interface markers** hides them, also in the export.

**The difference to the proxigram.** The proxigram measures along the normal of the surface,
everywhere at once; the cylinder measures along one direction you choose, in one place. A boundary
normal to the cylinder's axis shows as a step as sharp as the proxigram's. A boundary oblique to the
axis is crossed at different positions across the cylinder's width, and the step is smeared over
about 2 × radius × tan(angle between axis and boundary normal). Tilt the axis until the step is
sharpest, or use **Axis along view** after turning the camera to look along the normal. A wider
cylinder has more ions per bin and smaller error bars, but smears an oblique boundary more. The
marker lies on the axis only; the profile is an average over the cylinder's cross-section.

**Validation.** On a synthetic two-layer specimen with an oblique flat boundary (PME 0.4 and 0.8),
a cylinder of radius 4 nm normal to the boundary shows the step within 0.1 nm of where the boundary
is and 0.9 to 1.3 nm wide (ramp fit, five seeds), the same cylinder along z — 35° from the normal —
a step smeared over 3.9 to 6.1 nm (2 × 4 nm × tan 35° = 5.6 nm), and the marker lies within 0.5 nm
of the boundary (1 nm voxels, σ 1.5 nm). The profile is the proxigram's computation
bit for bit when the same ions and bins go in; which ions are inside was checked by hand for points
exactly on the mantle and the caps of an axis along z and of a tilted one.

<a id="interface-method"></a>

### Method details

The multiplicity proxigram plots the PME against the distance to an
interface. It is the interface between the multiple-event analysis and the
interface analysis and answers whether the evaporation behavior changes at a
layer boundary.

The view has two modes. The **plane mode** ([Scalar fields and smoothing](#interface-fields) to [The proxigram itself](#interface-proxigram)) approximates the
interface by one plane. For layered systems, as present in phase-change
materials, this is no essential restriction and spares the entire substructure
of triangle meshes and signed distance fields. The **isosurface mode** ([Isosurface mode](#interface-isosurface-mode))
keeps the curved surface at the threshold, split into features, for clusters,
diffuse regions or several boundaries in one dataset.

<a id="interface-fields"></a>

#### Scalar fields and smoothing

The concentration field arises, like the PME volume, from two 3D histograms
over the reconstruction coordinates: the ions of the target species divided
by all ranged ions. Voxels below a minimum occupancy are set to NaN instead
of zero, so that they are not later mistaken for a true zero concentration.

**Region selection.** A cuboid in reconstruction coordinates restricts the
ions considered. This is not a convenience but a necessity: a layered system
has several interfaces, and without a selection the plane fit would average
over all of them and give a meaningless result without anything being
noticed.

**Smoothing.** A raw voxel field is too noisy for an isosurface — why, and
how strongly, [Why smoothing before the plane fit is necessary](#interface-why-smooth) shows. The smoothing is a Gaussian kernel with
$\sigma$ in nm.

Decisive is the treatment of the NaN voxels. If they entered the convolution
as zero, every gap would pull the surrounding values down. Instead the field
is filtered together with a validity mask and then divided by the filtered
mask — a normalized convolution. The test criterion for this is elegant and
needs no calculation: a constant field with gaps must return exactly the
constant, independently of the kernel weights.

<a id="interface-why-smooth"></a>

#### Why smoothing before the plane fit is necessary

The local PME per voxel is not an exact value but a fraction from a finite
number of ions — the same fraction for which [Why the binomial formula is not sufficient](#statistics-events) gives the binomial
standard error

$$\mathrm{SE}(\mathrm{PME}) = \sqrt{\frac{\mathrm{PME}(1-\mathrm{PME})}{n}}$$

here applied to a single voxel with $n$ ions instead of to the whole dataset.
The spread thus goes like the square root of the reciprocal of the ion count
per voxel: fewer ions mean not just a coarser but a disproportionately
uncertain estimate. The error over events ([Local fractions and composition](#statistics-local)) per voxel can lie
somewhat above it, so the following argument applies, if anything, more strongly.

With the order of magnitude of thirty ions per voxel provided in
`interface_view.py` as the minimum occupancy and a PME near the default
threshold of 0.75 this gives

$$\sqrt{\frac{0.75 \cdot 0.25}{30}} \approx 0.08,$$

so a spread of around eight hundredths from the finite counting statistics
alone — before anything at all has been said about the actual structure of
the interface.

Against this stands the actual signal. An interface across which the PME
changes over twenty to thirty nanometers extends, at two nanometers voxel
size, over around ten to fifteen voxels. A total change of the PME of the
order of a few tenths over this distance gives a gradient of about one
hundredth per voxel. The noise from the previous paragraph thus exceeds this
signal by a factor of around eight — almost an order of magnitude.

**The consequence is concrete, not just theoretical.** An isosurface through
a field so dominated finds predominantly noise transitions instead of the
interface itself. This can be demonstrated directly: besides the crossing
points, `isosurface_points` also returns how many of them lay on x-, y- and
z-directed grid edges (see `app.interface_view`, display next to the plane
parameters). A well-resolved, truly planar interface concentrates these
crossings predominantly on the axis perpendicular to it; an isotropically
noisy field, in contrast, has no preferred direction and distributes them
approximately equally over all three axes; check the split the summary gives
before trusting a plane. The singular
value decomposition from [Plane fit by singular value decomposition](#interface-plane-fit) nevertheless supplies a plane for such
points without complaint; only this plane then describes nothing but the
isotropic noise itself.

**What the smoothing changes about this.** The default of eight nanometers
corresponds, at two nanometers voxel size, to $\sigma \approx 4$ voxels. A
Gaussian average of this width effectively averages over a neighborhood of
the order of a few dozen to a few hundred voxels — how many there are in the
individual case depends on the exact definition of this "effective" number of
independent contributions; $\sigma^3$ is no clean approximation for it, the
actual number is higher. The smoothing itself does not make the grid coarser
— the spatial resolution of the field stays at two nanometers, only its noise
component falls. Since the spread of a mean over $N$ approximately
independent contributions falls with $1/\sqrt N$, it falls, for an average of
this order, by about an order of magnitude, from around 0.08 to roughly 0.01
— to the same order of magnitude as the actual gradient of the interface.
Only thereby do the crossings at the actual interface emerge against the
noise, and the plane fit receives a signal it can actually describe.

The smoothing is thus no beautification of the display but a prerequisite for
the plane fit to give a meaningful result at all. It is therefore switched on
by default, with eight nanometers as the starting value.

**Caveat.** The trade-off goes in both directions. A smoothing width clearly
above the actual thickness of the interface broadens the transition
artificially and can falsify the position of the plane determined from the
isosurface — the smoothing then dampens not only noise but also the signal
itself. The root-mean-square distance from [Plane fit by singular value decomposition](#interface-plane-fit) therefore remains the
decisive check value even with smoothing activated, and the smoothing width
should not be chosen larger than necessary to suppress the noise described
above.

<a id="interface-isosurface"></a>

#### Isosurface without a triangle mesh

For a plane fit **points** are needed, not a mesh. Therefore the plane mode uses
no marching-cubes procedure, and no dependency on `scikit-image` is introduced.
(The isosurface mode, [Isosurface mode](#interface-isosurface-mode), does build a mesh, with pyqtgraph, for display and
export only.)

Instead all grid edges between neighboring voxel centers are checked for a
sign change relative to the threshold and the crossing point is linearly
interpolated. This is vectorizable; the only loop runs over the three axis
directions. Edges with a NaN at one end produce no crossing, since there is
nothing to interpolate.

The choice of the threshold is a subjective decision that noticeably
influences the result. This is so in the literature on iso-concentration
surfaces and cannot be programmed away, but should be stated when giving the
result.

<a id="interface-plane-fit"></a>

#### Plane fit by singular value decomposition

The best-fitting plane follows from the singular value decomposition of the
point coordinates centered on the centroid. It gives three orthogonal
directions, sorted by the spread of the points in them; the direction with
the smallest spread is the normal.

**Why not an ordinary regression.** A fit of the form $z = ax + by + c$
minimizes the distances along the $z$ axis. This axis, however, is chosen
arbitrarily and is no property of the interface. For a steeply standing
interface the procedure breaks down: small changes in $x$ and $y$ then
correspond to large changes in $z$. The singular value decomposition, in
contrast, minimizes the **perpendicular** distances to the plane and is thus
independent of the orientation.

**Quality measure.** The root-mean-square distance of the points from the
plane is the check value for the planarity assumption. If it is large
relative to the bin width, the interface is not planar or several interfaces
were captured — the fit is then meaningless but still gives a result. The
value must therefore be checked.

**Sign of the normal.** The singular value decomposition fixes only the axis,
not the direction. Without further specification the sign is arbitrary and
can flip between calls with slightly different point sets. A proxigram built
on it would then be mirrored without an error occurring — a mirrored normal
describes the same plane just as correctly. The view therefore orients the
normal explicitly (`orient_plane_towards_higher_field`): it points to the side
where the field — the smoothed field the plane was fit to, in the voxels that
count — is higher, so positive distances always lie on the enriched side
(higher concentration, higher local PME), as "positive inside" does in the
isosurface mode ([Isosurface mode](#interface-isosurface-mode)). The criterion is the mean of the field over the
valid voxels within three voxel widths of the plane on either side, the side
with the higher mean being positive. It is taken near the plane because a
specimen can hold other features further away (another layer) that say nothing
about this interface; the voxels at the plane are those the fit rests on. If a
side has no valid voxel there, or the means are equal, the whole grid decides,
and for a field without any valid voxel the normal gets a fixed sign (its
largest component positive). The result does not depend on the sign the fit
returned: a mirrored input gives the same normal bit for bit, and apart from
the sign of the normal and the mirrored distance axis every number is that of
the unoriented fit. The proxigram axis says "(+: higher field)".

<a id="interface-proxigram"></a>

#### The proxigram itself

With the plane fixed, the signed distance of each ion is a scalar product.
The proxigram ([Hellman et al. 2000](#ref-hellman-2000)) is the histogram of the share of ions from multiple events over
this distance, with a default bin width of 0.5 nm.

The reported error is calculated over events ([Local fractions and composition](#statistics-local)): each event
contributes with its ions in the respective distance bin. This is especially
important here because the ions of an event mostly land in the same distance
bin, so the correlation within a bin is strong, and the binomial error can come out too small. For the concentration proxigram
the same holds with the ranged ions as the denominator.

**Elements.** The atomic composition of an element over the distance is that of the Composition tab
([Element shares](#composition-elements), [Errors](#composition-errors)), bin by bin: each ranged ion
of a bin adds the atoms of its species to their elements, the share is the element's atoms over all
atoms of the bin, and the error comes from the same ratio estimator, each event contributing the
atoms of its ranged ions in the bin. Unranged and overlapping-range ions count for no element. The
atoms of each species come from the same function in both (`element_atoms`): summed over all bins
of a proxigram that holds every ion, the atoms are those of the Composition tab. Several
quantities are computed in one pass over the ions, each bit for bit as it would be alone.

**Margin to the specimen's surface.** The local PME of a specimen's
outer shell can differ from its inside; the study of the isosurface mode
([README](../studies/issue109_isosurface/README.md)) looked at the PME against the
depth below the specimen's surface, on synthetic data with a shell of known PME and on
measured data. The plane
mode leaves out the voxels within a margin (default 4 nm; 0 counts everything,
as before) of the specimen's surface, by the same rule and the same function as
the isosurface mode ([Isosurface mode](#interface-isosurface-mode), "Which voxels count": `isosurface_field`,
`valid_region`). Their field values are `NaN` before the smoothing, so no
isosurface point lies between them and the plane is fit to the interface
alone; and the proxigram takes only the ions in voxels that count
(`valid_ion_mask`; the voxel of an ion is the one the voxel counts put it in).
An ion outside the voxel grid — possible only with "Restrict to region", whose
grid covers the region only — is kept: nothing is known about its voxel, and
the proxigram is deliberately not restricted to the region (see
`InterfaceWorker`). The margin does not reach there. One control serves both
modes: the shell is a property of the specimen, and the same value makes the
proxigrams of the two modes comparable; the smoothing, whose useful value
differs between them (8 nm and 2 nm), stays a setting of each mode.

The margin was also checked on measured data. With a margin of 0 the result is that of the
version before it bit for bit (normal, points, proxigram); with a margin the results of the plane
mode change, the plateaus of the proxigram and the plane's RMS distance included. Compare the
plateaus at a margin of 0 and at the default to see how much the shell moves them. On synthetic data with a flat boundary
and a shell of PME 0.3 in the outer 2 nm of a cylinder
([test_interface_plane_mode.py](../tests/test_interface_plane_mode.py)), the margin gives plateaus within 0.01
and 0.02 of those of the inside (0.4 and 0.8), and no ion of the shell is
counted.

<a id="interface-isosurface-mode"></a>

#### Isosurface mode

Where the field shows features without one flat boundary — clusters, diffuse
regions, several inclined boundaries — a plane describes none of them. The
isosurface mode (`lime_apt.analysis.isosurface`) keeps the surface
at the threshold itself, splits it into features and measures the proxigram
across the surface of the features selected. The field and its smoothing are
those of [Scalar fields and smoothing](#interface-fields); without a margin (below) the field is the plane mode's bit for
bit. The margin is one setting of both modes ([The proxigram itself](#interface-proxigram)).

**Which voxels count.** (The plane mode takes the same rule, [The proxigram itself](#interface-proxigram).) A voxel counts if it holds at least the minimum
occupancy of ions and lies more than a margin (default 4 nm) below the
specimen's surface. The surface is taken as the boundary of the region below
the minimum occupancy that reaches the edge of the voxel grid; other voxels
below the minimum occupancy are holes inside the specimen, which count as
little but keep no margin around them. The margin is applied before the
smoothing, so the shell's values enter nothing. It is needed because the local
PME of a specimen's outer shell can differ from its inside: an isosurface
through such a shell wraps the specimen, and the proxigram then measures the
distance to the specimen's side rather than across the feature. Voxels that do
not count lie on neither side of the threshold: they belong to no feature, and
no surface runs between two of them. The error over events of a voxel's PME
([Local fractions and composition](#statistics-local)) lies only a few percent above the binomial error of its ion
count, so a minimum number of ions per voxel is a sufficient criterion; thirty
ions give an error of about 0.08 at a PME of 0.75 ([Why smoothing before the plane fit is necessary](#interface-why-smooth)).

**Smoothing moves curved surfaces.** Gaussian smoothing of a step across a
curved surface moves the level set at the step's midpoint inwards by about
$\sigma^2 H$, $H$ the sum of the two principal curvatures over two —
$\sigma^2/R$ for a sphere, $\sigma^2/(2R)$ for a cylinder. On synthetic data
with a known PME of 0.8 inside and 0.4 outside (2 nm voxels, five seeds, the
spread over the seeds in brackets):

| Shape | $\sigma = 0$ | $\sigma = 2$ nm | $\sigma = 4$ nm | $\sigma^2 H$ |
|---|---|---|---|---|
| Sphere, $R = 12$ nm: radius found $- R$ | −0.06 (−0.06…−0.05) | −0.42 (−0.44…−0.39) | −1.56 (−1.59…−1.51) | 0 / −0.33 / −1.33 nm |
| Cylinder, $R = 10$ nm | −0.04 (−0.06…−0.01) | −0.25 (−0.26…−0.22) | −0.93 (−0.95…−0.89) | 0 / −0.20 / −0.80 nm |

The proxigram moves with the surface. The plane mode's default of 8 nm would
move the surface of a sphere of 12 nm radius by about 5 nm; the isosurface
mode's default is therefore one voxel, 2 nm. Without smoothing, on the other
hand, the voxel noise of [Why smoothing before the plane fit is necessary](#interface-why-smooth) makes many small features (on the synthetic sphere
four to nine, of which only the sphere has ten voxels or more); a minimum
feature size (default 10 voxels) drops them.

**Features.** The voxels that count on one side of the threshold are split into
connected regions with 26-connectivity: voxels that share only a corner belong
to the same feature. With it, the corners of a marching cube on the same side of
the threshold always belong to one feature, so every triangle of the surface
belongs to exactly one. Each feature is listed with its voxels, volume, ions
(the counts the field was made of), ion-weighted centroid, and its field value
as a whole — the sum of the numerator counts over the sum of the counts, not a
mean of voxel ratios. A feature next to a voxel that does not count, or on a
face of the grid, is marked: its surface is cut off there. In a narrow specimen
that is the rule rather than the exception.

**The selection across computations.** A change of settings numbers the features
anew (largest first), so the numbers say nothing about which feature is which.
The selection is carried over by what the features are: on the same grid, each
selected feature goes to the new feature it shares most voxels with, provided
that overlap is at least half of the smaller of the two (a feature that shrinks
to its core or grows stays; one that splits keeps its larger part; one that
merges gives its selection to the merged feature); on another grid (voxel size,
region) the new feature that contains the old one's centroid. Half of the
*smaller* feature, not of the old one, because a threshold raised a little can
shrink a feature to 12 % of its voxels, all of them inside it. A centroid can lie
outside a ring-shaped feature: there the second rule loses a feature the first
would keep. If every feature was selected, every feature is selected afterwards;
a selected feature with no counterpart is named in the hint line ("1 selected
feature no longer found"). The other side of the threshold, another dataset and
the plane mode in between select every feature again. `carry_selection` in
`lime_apt.analysis.isosurface`, checked in [test_isosurface_carry_selection.py](../tests/test_isosurface_carry_selection.py).

**The surface** (for display and export only) is the marching-cubes surface of
the field (pyqtgraph, Bourke's tables; [Lorensen & Cline 1987](#ref-lorensen-1987); [Bourke 1994](#ref-bourke-1994)), with the voxels that do not count filled
from the mean of their counting neighbors. A triangle is kept if a vertex of it
lies on a grid edge between two counting voxels; its other vertices may come
from the filling and reach at most one cube into the region that does not
count. So every crossing between two counting voxels has its surface. (Dropping
every cube with a non-counting corner instead leaves crossings between two
counting voxels without a surface and makes a sign change without a surface
next to every such voxel.)

**Signed distance.** The proxigram needs the signed distance of every ion to the
surface of the selected features, positive inside, to the nearest selected
surface where there are several. It is computed on the voxel grid, without the
mesh:

1. The voxels at the surface are the counting corners of every cube that holds a
   grid edge crossing from a selected feature to a counting voxel of the other
   side. For each, Newton steps on the trilinearly interpolated field find its
   nearest surface point; a point that runs off (farther than a cube diagonal,
   not at the threshold, or in a cube without such a crossing) is replaced by
   the linear crossing on the voxel's own edge, as marching cubes places it.
2. The feature transform of the Euclidean distance transform gives every voxel
   its nearest surface voxel, and with it a surface point. That point lies
   beside the voxel's own nearest one, which makes the distance too large by
   about the square of the offset over twice the distance — up to 0.4 voxel one
   or two voxels off a sphere. Two passes in which every voxel takes over the
   surface point of a neighbor (of its 26) that is nearer remove that; more
   passes change nothing measurable.
3. A voxel that does not count takes the sign of most of its counting
   neighbors: otherwise the sign would change between a feature and the region
   that does not count, where there is no surface, and the interpolation would
   make a zero crossing out of nothing.
4. The distance at the voxel centers is interpolated trilinearly to the ions.

On the synthetic sphere (2 nm voxels, $\sigma = 2$ nm) the distance on the grid
deviates from the exact distance to the triangles by 0.14 nm at the 95th
percentile (0.07 voxel, about a quarter of a proxigram bin of 0.5 nm), with
0.13 nm when the surface points are taken from the triangles instead of Newton
steps. The plain distance transforms of the voxel masks, less half a voxel,
deviate by 0.82 nm, with a bias of +0.38 nm — too coarse for 0.5 nm bins. Near cut
edges the deviation can be larger, since the marching-cubes surface reaches one cube
further there than the surface points of the grid. An exact distance for every ion would take tens of
microseconds per ion even on all cores, hours for a large dataset, and needs a
spatial index the Windows program does not ship.

**The proxigram** bins the ions of counting voxels by that distance, with the
counts and the error over events of [The proxigram itself](#interface-proxigram). Ions in voxels that do not count are
left out: their distance is markedly less accurate, and their side of an open
surface is a convention. On request the ions whose nearest surface voxel lies
next to a non-counting voxel are left out too: their distance probably runs to
the cut-off edge of the surface rather than across it. With several features
selected, one curve measures the distance to the nearest selected surface; each
feature can have a curve of its own, over the distance to its own surface. On
the synthetic sphere and cylinder, away from the surface ($|d| > 1.5$ nm), the
proxigram agrees with the known PME of either side within its errors (largest
deviation 3.2 errors over 30 bins and five seeds, root mean square 0.9 to
1.0), and its step lies where the surface was found (−0.08 to −0.13 nm without
smoothing). The same holds for a concentration as the field and as a
proxigram quantity.

**Features that are not structure.** Pole and zone lines — where the detector
sees more or fewer ions, and of other multiplicity, along crystallographic
directions — change the local PME along columns through the whole
reconstruction. The isosurface mode finds them as columnar features along $z$;
they say nothing about the specimen's microstructure.

There is no reference implementation elsewhere, so no reference comparison:
the validation is the synthetic data with a known answer, the exact distance to
the triangles, and agreement with the plane mode on a flat boundary.

<a id="interface-export"></a>

### Export

- **Export plot…** (the button in a plot's top right corner, or a right click): the **3D image**
  as PNG or PDF — the rendering on screen, cut to its content, with the axis labels or the scale bar
  and the color bar ([Units and sizes](#export-units)) — and the **Proxigram** as PNG, SVG or PDF.
  Their parameters record the mode, the field and target species, voxel size, minimum occupancy,
  smoothing and σ, threshold, margin, the display settings, the region (if restricted) with its
  bounds, the proxigram's quantities, bin width, maximum distance and minimum ions; in the plane mode
  the summary of the plane, in the isosurface mode the feature options, the selected features and
  the line above the table.
- **Export data…** of the proxigram (same menus): CSV, standard or "CSV for Excel (German locale)"
  ([Exporting the data](#export-data)): the bin centers (`x [nm]`), the value and its `error`; the
  value's column says what it is (`PME fraction`, `<ion> concentration fraction`, `<element> atomic
  fraction`, always a fraction, also where the plot shows at.%; the picture's metadata gives the plot's `y range` in at.%, as shown). With several quantities one row per
  bin and a pair of columns per quantity, the first quantity's as with one, every further one's
  error `<its column> error`; a cell is empty where that quantity's bin is left out. With **One
  curve per feature** in long format, `series` naming the selection and each feature.
  The 3D image has no data export.
- **Export table…** (isosurface mode, below the feature table): the feature list as CSV, both kinds
  as above, with the parameters as comment lines ([Tables and surfaces](#export-tables)): one row per feature, in number order, with
  `feature`, `voxels`, `volume [nm³]`, `ions`, `centroid x [nm]`, `centroid y [nm]`, `centroid z
  [nm]`, `touches edge`, `edge voxels` (its voxels on the edge), the field inside (`local PME
  fraction inside` or `<species> concentration fraction inside`) and `selected`.
- **Export surface…** (isosurface mode) → **All features…** or **Selected features…**: the surface
  as a binary PLY file for ParaView, MeshLab or Blender ([Tables and surfaces](#export-tables)): every
  vertex as x, y, z in nm, every triangle with the number of its feature (`feature`); the header's
  comment lines record the LIME version and commit, the version of the export format, the time of
  the export, the dataset, the range file with its SHA-256 and the settings the surface was computed
  with. Without features, or without a selection for **Selected features…**, a message says so; so
  does a choice of features without a single triangle (every voxel that counts on one side of the
  threshold), and no file is written.
- The plane's summary is recorded in the parameters of both plots (`fitted plane`).
- With the cylinder ROI the plot is the profile along the cylinder; its parameters record the
  profile (`Profile`), the cylinder's center, radius and length, the axis' angles and its unit
  vector, the note that the position is measured from the cylinder's center, positive along the
  axis, and — with **Show interface markers** — the positions of the interface markers
  (`Interface crossings [nm]`). The data export has the positions as `x [nm]`; the markers are not
  data and not in it.

<a id="volume-3d"></a>

## 14. 3D volume

<a id="volume-3d-what"></a>

### What it shows

Where in the specimen ions evaporate in multiple events, or as molecular ions: a quantity per
voxel of a cubic grid, as a semi-transparent volume, or projected onto a plane as a 2D map, with a
1D profile beside it. **Quantity** chooses which:

- **PME**, the probability of multiple events: of the ions of a voxel, the fraction in an event of
  more than one ion ([Local PME of a selection](#volume-3d-local-pme)); **Ions** can restrict it to
  one species or to the unranged ions;
- **PMI**, the probability of molecular ions: of the ranged ions of a voxel, the fraction whose
  species has more than one atom — the Composition tab's PMI for the ions of the voxel
  ([PMI per voxel](#volume-3d-pmi)). It needs a range file.

**Display** *3D* shows the volume, turned with the mouse; *2D* the quantity pooled along a direction
of view, top or side, on the same pixels as the Field tab's map of that view
([Projections](#volume-3d-projections)). The profile beside it runs along an axis of the volume or of
the map. Neither the PME nor the PMI is corrected for the detection efficiency
([Comparability between instruments](#multiplicity-comparability)).

<img src="user_guide/img/volume_3d_light.png" width="922" alt="The 3D volume tab: the local PME of the structured dataset as a volume with two faint spheres of higher PME, the color bar from 0 to 1 and the profile along z, which steps down at a depth of about 50 nm and has two bumps from the spheres.">

*The local PME of the structured synthetic dataset ([Screenshots](#appendix-screenshots)) at 2 nm
voxels and a minimum occupancy of 10. The profile along z, over the depth, shows the boundary (a step
at 50 nm depth, z = 40 nm) and the two spheres (bumps); in the volume they are faint at the opacity of
10 %.*

<img src="user_guide/img/volume_3d_map_light.png" width="922" alt="The 3D volume tab in the 2D display: the side view at 0 degrees of the local PME, with the boundary at z = 40 nm between a lower PME below and a higher one above, the two spheres as lighter disks, and the pooled profile beside it.">

*The same as a 2D map, side view at θ = 0° (the x–z plane): the boundary and the spheres stand out
more than in the volume, since every pixel pools all ions behind it; a sphere's contrast is diluted
by the material in front of and behind it.*

Without a usable OpenGL (Remote Desktop, a virtual machine) the place of the 3D image shows a notice
instead ([Error messages](#errors)); the 2D display, the profile and every other tab work.

<a id="volume-3d-how"></a>

### How to use it

1. Load a dataset ([Loading data](#getting-started-loading)), with its range file for the PMI or a
   selection of ions, and open the tab **3D volume**. It computes when it is shown for the first
   time.
2. Choose the **Quantity**, and for the PME under **Ions** all ions, one species or the unranged
   ions.
3. Set the **Voxel size** and the **Minimum occupancy**: a voxel needs enough ions for its value to
   mean something, and a small voxel size makes a very large grid (a warning says when).
4. Turn the volume with the mouse: drag to rotate, drag with the right or middle button to pan, the
   wheel zooms ([Working with plots](#getting-started-plots)); **Reset view** returns to the first
   view. The groups **Color** and **3D rendering** change only how it is drawn.
5. For a map, set **Display** to *2D* and choose the **View** in the group **Profile and map**: *Top
   (x–y)* or *Side* with its angle θ. Rest the mouse on a pixel for its numbers.
6. Choose the **Profile axis**: x, y or z of the volume, or the horizontal or vertical axis of the
   map.
7. To see how the voxel values are distributed, open **PME histogram** (**PMI histogram** for the PMI)
   below the plots; it needs the 3D display. Set its **Bin width** if the default does not suit.
8. Export the 3D image, the map, the profile, the histogram or their data with the button in a plot's
   top right corner ([Export](#volume-3d-export)).

Voxel size, minimum occupancy, selection of ions and quantity compute the volume again (the counts
are kept, so only what changed is counted again); color, opacity, interpolation, axes and grid
compute nothing; the bin width of the histogram only counts the voxels again, never the ions.
Switching between 3D and 2D, between top and side or to another profile axis does
not count again; another θ does ([Computing and caching](#volume-3d-caching)).

<a id="volume-3d-settings"></a>

### Settings

"Remembered" means the program restores the value the next time the tab opens, for every dataset
([Remembered settings](#getting-started-remembered)); **Reset to defaults** sets every remembered
setting of this tab back to its default. The settings changed most often stand in the row at the
top; the others sit in three collapsible groups below it, **Color**, **3D rendering** and **Profile
and map** ([Settings groups](#getting-started-settings-groups)). The selection of ions depends on the
range file and is not remembered; nor are the camera and the color range.

| Setting | Default | Remembered | What it does |
|---|---|---|---|
| **Quantity** | PME | yes | *PME*: the fraction of the (selected) ions of a voxel in multiple events. *PMI*: the fraction of the ranged ions of a voxel whose species is molecular. Without a range file the PMI cannot be chosen (grayed out) and the PME is shown. |
| **Ions** | All ions | no | Only for the PME: *All ions*, one species of the range file, or *Unranged* (ions in no range, also those of a species deselected in the species list). Each selected ion counts with the size of its whole event. The minimum occupancy then counts the selected ions. Grayed out for the PMI and without a range file. |
| **Display** | 3D | yes | *3D*: the volume. *2D*: the quantity pooled along the direction of **View**, per pixel of the voxel size. |
| **Voxel size** | 1.00 nm | yes | Edge length of the cubic voxels, and the pixel size of the 2D map. A warning above the image names the size of the grid when it gets very large (slow, much memory, too large for the graphics card). Range 0.05 to 1000 nm. |
| **Minimum occupancy** | 3 | yes | Ions a voxel (a pixel in 2D) needs to be drawn: the selected ions for the PME, the ranged ions for the PMI. Voxels with fewer are transparent, pixels with fewer empty. Range 1 to 1 000 000. |
| **Color scale** (*Color*) | turbo | yes | The color scale of the volume, the map and their color bars (turbo, viridis, plasma, inferno, magma). |
| **Fix range to 0–1** (*Color*) | on for the PME, off for the PMI | yes, per quantity | The color range 0 to 1, so pictures of different datasets compare by eye; unticked, the range of this dataset's values. The PMI can lie close to 1, where 0–1 shows little contrast; so it starts unticked. The box shows the choice of the quantity shown. |
| **Color min**, **max** (*Color*) | auto | no | The ends of the color scale, within 0 to 1; the handles of the color bar set the same, a double click on the bar (or **Reset color range to auto** in its menu) goes back to 0–1 or the data's range, as **Fix range to 0–1** says. |
| **Opacity** (*3D rendering*) | 10 % | yes | Opacity of each visible voxel; it adds up along the line of sight. Range 1 to 100 %. |
| **Interpolation** (*3D rendering*) | 100 % | yes | From sharp voxel boundaries (0 %) to full interpolation between neighboring voxels (100 %), for the drawing only ([Volume rendering](#volume-3d-rendering)). 0 % shows the voxel grid as it is. |
| **Show axes** (*3D rendering*) | on | yes | The axis cross with its labels; unticked, a scale bar instead. |
| **Grid** (*3D rendering*) | off | yes | Gray lines on the three back faces of the volume's box, spaced by the scale bar's length. |
| **Profile axis** (*Profile and map*) | z (3D), vertical (2D) | yes, each | 3D: the axis x, y or z the profile runs along, the mean of the voxel values over the other two. 2D: the horizontal or vertical axis of the map, each point the pooled value of a slice across it ([Pooled local PME per pixel](#volume-3d-pooled-pme)). Along z the profile is drawn over the depth. |
| **View** (*Profile and map*) | Top (x–y) | yes | Only in 2D: *Top (x–y)*, every ion summed along z, or *Side*, summed along the direction at the angle θ ([Definition](#volume-3d-projection-definition)). |
| **θ** (*Profile and map*) | 0.0° | yes | Only for *Side*: the angle about the z axis, 0° the x–z plane, 90° the y–z plane; the buttons **0°** and **90°** set them. Range 0 to 180°. Each step computes the map again; a computation running is canceled. |
| **Reset view** | – | – | The camera back to its first view of the dataset. |
| **PME histogram** (section below the plots) | closed | yes, open or closed | Opens the histogram of the voxel values ([Reading the result](#volume-3d-reading)). The state is kept like that of a settings group; **Reset to defaults** leaves it. |
| **Bin width** (*PME histogram*) | 0.01 | yes | Width of a histogram bin, in units of the PME (or PMI), which runs from 0 to 1: 0.01 gives 100 bins. Range 0.001 to 0.5. It only counts the voxels again. |

<a id="volume-3d-reading"></a>

### Reading the result

**The 3D image.** Every voxel with at least the minimum occupancy, colored by its value; voxels with
fewer ions are transparent rather than colored, since their value is not reliable. Opacity adds up
along the line of sight: a deep volume looks solid, and a small feature with a value close to its
surroundings disappears in it — lower the opacity, look along another direction, or use the 2D
display. The axis cross is drawn along the edges of the volume's box (x blue, y yellow, z green);
**Show axes** unticked draws a scale bar instead. Interpolation smooths the picture and hides the
voxel size; set it to 0 % to see the voxels.

**The color bar** names the quantity ("local PME", "PMI"). Its range is 0 to 1 or the data's, as
**Fix range to 0–1** says; dragging a handle moves that end.

**The 2D map.** Every pixel is the pooled value of all ions behind it: for the PME the selected ions
of multiple events over the selected ions, both summed along the line of sight; for the PMI the
ranged ions of molecular species over the ranged ions. It is not a mean of the voxels behind it.
The map has equal scales (1 nm across is 1 nm up). Rest the mouse on a pixel: the line below the map
gives its position, its two counts and its value. A map in which no pixel reaches the minimum
occupancy says so and suggests a larger pixel size or a lower minimum occupancy. Whatever lies along
the line of sight adds up: an interface shows sharply only when viewed along its plane.

**The profile.** In 3D the mean of the voxel values over the two other axes, each filled voxel
counting the same; in 2D the pooled value of each slice across the chosen axis of the map. The two
differ where the value changes with the occupancy, for example at the specimen's edge, where the
voxels are thinly filled ([Pooled local PME per pixel](#volume-3d-pooled-pme)). Along z the profile
runs over the depth below the top of the reconstruction. Zoom with the mouse; a double click shows
the whole profile again.

**The histogram.** The section **PME histogram** (**PMI histogram** for the PMI), closed at first,
counts the valid voxels by their value: *x* is the PME from 0 to 1, *y* the number of voxels in each
bin. Valid voxels are those that meet the minimum occupancy; the others have no value and are left
out, so the bars add up to the number of valid voxels, which the line below the plot gives with the
mean and the median of the values. The values are exactly those of the volume on screen, taken from
the same result: nothing is counted over the ions again, and a changed bin width only counts the
voxels again. Every voxel counts once, whatever its number of ions, so the sparsely filled voxels
at the specimen's edge weigh as much as full ones; raise the minimum occupancy to leave them out.
How to read it: one narrow peak means a uniform specimen, several peaks regions of different
behavior (compare with the volume), a tail towards 1 a part with many multiple events. The
histogram follows the volume (dataset, voxel size, minimum occupancy, ions, quantity) and is empty
in the 2D display, whose pixels pool the ions along the line of sight and are not voxels. For the
distribution over *ions* see the [Multiplicity tab](#multiplicity-what). Narrow bins show detail but
also noise: with few voxels, widen them.

**Notices.** A selection of ions without a single ion, or a PMI without a ranged ion, is said so in
place of the volume. Without OpenGL a notice stands in place of the 3D image
([Error messages](#errors)).

<a id="volume-3d-method"></a>

### Method details

<a id="volume-3d-local-pme"></a>

#### Local PME of a selection

The 3D volume view with the quantity PME can
restrict the local PME to the ions of one species or to the unranged ions.
For a selection S and a voxel v

$$
\mathrm{PME}_S(v) = \frac{\#\{\,i \in S \cap v : m(i) > 1\,\}}{\#\{\,i \in S \cap v\,\}}
$$

where m(i) is the multiplicity of the *whole* event of ion i, selected ions
or not — the second of [The three variants](#multiplicity-variants), applied per voxel. It answers: of the
ions of this species here, which fraction evaporated together with at least
one other ion? The other variant, the fraction of all ions of the events that
contain a selected ion, was not chosen: an event of eight ions is far more
likely to contain an ion of a given species than a single event is, so it
rises with the event size alone, and it counts the accompanying ions at
their own positions, also in voxels without a selected ion.

Details: the minimum occupancy applies to the selected ions of a voxel (the
denominator above), so a rare species leaves many voxels empty. The voxel
grid is that of all ions, so the voxels of every selection coincide.
"Unranged" are the ions in no range (`assign_species` gives −1), including
those of a species deselected in the species list; ions in ranges of several
species (ambiguous, −2) belong neither to a species nor to "Unranged", only
to "All ions" — the same rule as the concentration of the interface view
and the ranged-only multiplicity statistics. The error per voxel is taken
over the events with selected ions in the voxel ([Local fractions and composition](#statistics-local)). "All ions"
is the computation without a selection, bit for bit.

There is no reference output of another program for a selection: the
selection is validated only against a NumPy computation of the formula above
([test_pme_selection.py](../tests/test_pme_selection.py)).

<a id="volume-3d-pmi"></a>

#### PMI per voxel

The 3D volume view ("Quantity:
PME | PMI") shows the PMI of the ions in each voxel v instead of the local PME:

$$
\mathrm{PMI}(v) = \frac{\#\{\,i \in v : s(i) \ge 0,\ n_\mathrm{atoms}(s(i)) > 1\,\}}
                       {\#\{\,i \in v : s(i) \ge 0\,\}}
$$

where s(i) is the species index of ion i (`assign_species`: −1 unranged, −2
ambiguous). It is the Composition tab's computation
(`composition.molecular_ion_fraction`) with its two ion sets counted per
voxel instead of once: the numerator is the ranged ions of a molecular
species, the denominator all ranged ions, both counted over ions and with the
same predicate (`composition.ranged_and_molecular` is used by both). Summed
over all voxels they are therefore exactly `n_molecular` and `n_assigned` of
the whole tip, and the sum ratio equals its `fraction` bit for bit
([test_pmi_volume.py](../tests/test_pmi_volume.py), on a synthetic dataset with a range file, for
the 3D volume and for the 2D map). The voxel grid is that of all ions, the
same voxels as for the PME. The minimum occupancy applies to the denominator,
the ranged ions of a voxel. The species of the species list count as in the
Composition tab (`effective_ranges`: a deselected species is unranged).

Differences to the whole-tip value: no error is shown per voxel, as for the
PME volume (the Composition tab's error is taken over events, [Local fractions and composition](#statistics-local);
a per-voxel version would need the events cut at the voxel borders), and the
"Ions" selection does not apply to the PMI, which is always that of all ranged
ions (a species is either molecular or it is not, so its share would be 0 or
1). Without a range file the PMI cannot be determined: "Quantity" is grayed
out and the view shows the PME. Not corrected for the detection efficiency
([Comparability between instruments](#multiplicity-comparability)): ions lost to it are missing from both counts. The 2D display
pools the two counts along the line of sight as for the PME ([Projections: top and side views](#volume-3d-projections)),
`molecular_ion_map_counts`.

<a id="volume-3d-rendering"></a>

#### Volume rendering

The 3D views (3D volume and Interface) draw the voxel grid as a stack of slices, in four points
each measured against the intended picture:

- The color is assigned after the interpolation, not before (a hardware-side RGBA averaging of
  colors desaturates the colormap).
- Triangle instead of bilinear interpolation per slice plane.
- Orthographic instead of perspective projection.
- A fixed color range of 0 to 1 by default instead of automatic scaling to the data's range, so
  that two datasets or two views of the same quantity have the same colors.

The interpolation slider defaults to 100 %. Interpolation smooths the display and thereby hides the
actual voxel resolution; the slider at 0 % shows the raw voxel grid.

Measurement evidence, discarded hypotheses, the coupling to pyqtgraph
internals and the measurement procedures used are in
[volume_rendering.md](../docs/volume_rendering.md) of the repository, not here.

<a id="volume-3d-projections"></a>

#### Projections: top and side views

The field view and the 3D volume view (PME or PMI) can show their quantity as a 2D map of a
projection of the reconstruction, with the same controls and the same
pixels, so the two maps can be laid over each other. Code:
`lime_apt.core.projection` (the geometry), `multiplicity.projection_edges`,
`multiplicity_map_counts`, `multiplicity_map_from_counts`,
`multiplicity_map_profile`, `field.field_projection_map`; reference in plain
NumPy: `reference.pme_volume.projected`, `multiplicity_map`, `map_profile`,
`reference.field.projection_field_map`.

<a id="volume-3d-projection-definition"></a>

##### Definition

A projection sums every ion along a direction of view onto a plane.

- **Top (x–y):** along z, axes x (horizontal) and y (vertical).
- **Side at θ** (0° ≤ θ ≤ 180°, about the z axis): along
  $w = -x\sin\theta + y\cos\theta$, axes $u = x\cos\theta + y\sin\theta$
  (horizontal) and z (vertical). θ = 0° gives the x–z plane, 90° the y–z
  plane. u to the right and z up means $u \times z = -w$ points out of the
  screen: the viewer looks along +w, at 0° from −y (x to the right), at 90°
  from +x (y to the right). θ and θ + 180° are mirror images (u → −u), so
  0–180° covers every side.

The vertical axis is z of the reconstruction, not the depth. Where z falls with the
measurement, as in a reconstruction that puts the first ions at the top, the first ions
are at the top of the map. The profile along z is drawn over the depth as in the 3D view.

For θ = 0°, 90° and 180° the horizontal coordinate is x, y and −x as stored,
not computed: cos 90° is 6.1·10⁻¹⁷ in floating point, not 0, and u would then
differ from y in the last bits. For every other angle u is computed in
float64 from the float32 coordinates. An ion whose exact u lies on a pixel
edge falls on the side the rounding of u gives it; the edge rule is that of
`np.histogramdd` (half-open pixels, the last one closed). θ is kept rounded to
10⁻⁶ degrees, so the cache key and the computation agree.

**Pixels** are squares of the pixel size from the smallest coordinate of all
ions along each axis of the map, k·b above it up to past the largest (the rule
of the 3D grid). Consequences:

- For the top view and the side views at 0° and 90° the pixels are the
  columns of the 3D grid of the same size: the 2D counts are the 3D counts
  summed along z, y and x, bit for bit (counts are whole numbers in float64;
  tested with and without a species selection).
- The field's top and side maps use the same rule, from all ions, whatever
  the event selection. A field map of 2 nm and a PME map of 1 nm share every
  edge (edge k of the coarser grid is edge 2k of the finer), up to the end of
  the coarser grid, which may reach one coarse pixel beyond the finer one's.
- For another angle the u edges come from the extremes of u at that angle,
  so the extent of the map changes with θ.

Equal scales: 1 nm across is 1 nm up, on screen (aspect-locked plot) and in
the export (`aspect_locked`, [Exporting plots and data](#getting-started-export)).

A projection adds up whatever lies behind each other along the line of sight:
an interface shows sharply only when it is viewed along its plane, and every
map's contrast is diluted by the material in front of and behind a feature.

<a id="volume-3d-pooled-pme"></a>

##### Pooled local PME per pixel

Per pixel $p$, over the selected ions $i$ projected onto it:

$$\mathrm{PME}_p = \frac{\sum_{i \in p} [m_i > 1]}{\sum_{i \in p} 1},$$

both sums along the line of sight, $m_i$ the multiplicity of ion $i$'s whole
event. That is the PME of every ion behind the pixel, not a mean of the PMEs
of the voxels behind it: a mean would count a voxel with 3 ions as much as one
with 300. The selection (a species, the unranged ions) is that of
[Local PME of a selection](#volume-3d-local-pme); the minimum occupancy applies to the summed number
of selected ions. No error per pixel: the 3D view shows none either. A map in
which no pixel reaches the minimum occupancy says so on the map (with the
advice of a larger pixel size or a lower minimum occupancy) instead of
showing an empty area.

The profile of the 2D map pools the same way, per slice across the chosen
axis of the map: its selected ions of multiple events over all its selected
ions, both summed over the other axis; the minimum occupancy applies to the
slice's sum, so a slice counts even if each of its pixels is below it. The 3D
view's profile (`multiplicity_profile`) is unchanged: the unweighted mean of
the voxel PMEs over the two other axes, after the minimum occupancy per
voxel. The two profiles therefore differ wherever the PME varies with the
occupancy — at the edge of the specimen, where the voxels are thinly filled,
the 3D profile gives those voxels the weight of full ones.

<a id="volume-3d-caching"></a>

##### Computing and caching

The PME pixel counts are counted in blocks on the thread pool like the 3D
counts (`core.histogram.count_histograms`, the n-dimensional form of
`count_volumes`, summed in block order) and kept in the dataset's result
cache, keyed by range file, pixel size, ion selection and projection (view,
θ): switching between 3D and 2D, Top and Side, or another minimum occupancy
or profile axis does not count again; another θ does. The field's map is
part of its cached result; a result for another map of the same settings
takes the whole measurement and the course from a cached one (only the map
is computed). Changing θ while a map is computed cancels it (both views),
so turning θ step by step computes the last angle, not every one passed.

The field's ratio over events runs on the thread pool too, and the first
computation of a pair makes the whole measurement, the course and the map in
one pass over the ions ([The field: computing on threads, in one pass](#architecture-field-threads)).

<a id="volume-3d-export"></a>

### Export

- **Export plot…** (the button in a plot's top right corner, or a right click): the **3D image** as
  PNG or PDF — the rendering on screen, cut to its content, with the axis labels or the scale bar and
  the color bar ([Units and sizes](#export-units)); the **2D map** (exported as "2D map", on equal
  scales) and the **Profile** (exported as "Profile") as PNG, SVG or PDF. Only the plots of the
  display shown can be exported: the 3D image in 3D, the map in 2D. The parameters record the
  quantity, the selection of ions (for the PME), the display, the voxel or pixel size, the minimum
  occupancy, the profile axis and the color scale with its range; for the 3D image also opacity,
  interpolation, axes and grid; for the map the view with θ, and how a pixel's value is pooled
  (`PME fraction per pixel`, `PMI fraction per pixel`).
- **Export data…** (same menus) of the map and the profile: CSV, standard or "CSV for Excel (German
  locale)" ([Exporting the data](#export-data)). The map: one row per pixel with its edges in nm,
  `value`, and the two counts it is made of — `selected ions` and `selected ions in multiple events`
  for the PME, `ranged ions` and `ranged ions of molecular species` for the PMI; a pixel below the
  minimum occupancy has an empty `value`. The profile: the edges of each step (`x_low`, `x_high`) and
  its value `y`. The 3D image has no data export.
- The **histogram** (exported as "Histogram", PNG, SVG or PDF; its data as CSV) can be exported while
  its section is open and the 3D display is shown. The data file has one row per bin: the left and
  right edge of the bin (`x_low`, `x_high`) and the number of voxels (`voxels`), under the metadata
  header as for every export. The parameters record the quantity, the selection of ions (for the PME),
  the voxel size, the minimum occupancy and the histogram bin width.

<a id="meta-analysis"></a>

## 15. Meta analysis

<a id="meta-analysis-what"></a>

### What it shows

Several measurements of a series side by side — for example the same material at different laser
pulse energies. The page **Meta analysis**, the entry above the dataset list, is not a tab of a
dataset: it reads the `.epos` files of a series one after the other, keeps of each only its
**result**, and plots any two quantities against each other:

- a **table** of the measurements, one row each: its files, its status, and what you know about it
  (laser pulse energy, temperature, instrument, …), entered by hand;
- a **plot** of the **mean values** of the measurements — PME, PMI, mean fragment size, atom fractions,
  the field of every charge state pair, or a value entered by hand — with their errors over events,
  the **local values** of each measurement (per pixel of a top or side view) as a cloud of points,
  and **fits** across the measurements;
- the **fit results** below the plot's controls: the measure q of an earlier evaluation script
  ([q](#meta-analysis-q)), the curvature, the slope and curvature at the center of the data, R² and
  the parameters.

Every mean value is the value the dataset's own tab shows, computed by the same function: PME as in
Multiplicity (all ions), PMI, mean fragment size and atom fractions as in Composition, the field of
a pair as in Field ([One result per measurement](#meta-analysis-results)). A session — the
measurements, what was entered and the results — is saved as a `.limecompare` file without the
datasets.

<img src="user_guide/img/meta_analysis_light.png" width="928" alt="The meta analysis page: the buttons, the settings of the series, the table of five synthetic measurements with laser pulse energies of 20 to 60 pJ, the plot of the PME against the field with the means colored by the laser energy, the local points as faint clouds, a quadratic fit through the means and the compact legend inside the plot, and beside it the plot's controls and the fit results.">

*Five measurements of a synthetic series ([Screenshots](#appendix-screenshots)), in which the share of
Al²⁺ and of multiple events falls from one to the next, with laser pulse energies of 20 to 60 pJ
entered by hand: PME against the field of the pair Al ++/+, the means colored by the laser energy,
the local points of the top view at 5 nm, a quadratic fit through the means.*


<a id="meta-analysis-how"></a>

### How to use it

1. Click **Meta analysis** above the dataset list. The page replaces the tabs of a dataset; a click
   on a dataset returns to them.
2. **Add measurements…** asks for one or more `.epos` files and adds a row for each. Give every row
   its range file: select rows and click **Range file…**, double-click a row's cell in the column
   Range file, or select one row with its range file and click **Range file for all**. **Remove**
   removes the selected rows with their results.
3. Enter what you know about each measurement in the table — label, laser pulse energy, pulse rate,
   base temperature, detection rate, material, instrument, detection efficiency, notes: double-click
   a cell. The date is proposed from the file's modification time.
4. Check the settings common to all measurements: the **Pairs** shown, their isotopes, the **Pixel
   size** and **View** of the local values, the minimum occupancies per pixel.
5. Click **Compute**. The rows are computed one after the other — each file is read, reduced to its
   result and dropped — with a progress bar; **Cancel** stops: the measurement in progress stays as
   it was, finished ones keep their results. A row's status says *done*, *failed* (with the reason in its
   tooltip), *pending* or *outdated*.
6. Choose the quantities on the axes (**x**, **y**), the coloring and the fits beside the plot. These
   choices compute nothing.
7. **Save session…** writes a `.limecompare` file; **Open session…** opens one. **Export table…**
   writes the table, **Export fit parameters…** the fit results, the plot's export button the plot
   and its data ([Export](#meta-analysis-export)).

A pixel size or view other than the one a result was computed with makes its row *outdated*: it is
not plotted until it is computed again. Another choice of isotopes for a pair computes only that
pair again ("Al ++/+ outdated" in the status). Choosing other pairs to show, other axes or other
minimum occupancies computes nothing.

<a id="meta-analysis-settings"></a>

### Settings

"Remembered" means the program restores the value the next time the page opens
([Remembered settings](#getting-started-remembered)); **Reset to defaults** sets every remembered
setting of the page back to its default. The measurements, their metadata and results, the pairs
shown and their isotopes, and the element of the atom fractions belong to the session: the session
file keeps them, and they are not remembered as settings.

Settings of the series (above the table; another value of the first three needs computing again):

| Setting | Default | Remembered | What it does |
|---|---|---|---|
| **Pixel size** | 5.0 nm | yes | Size of the square pixels of the local values, the same for every measurement; 5 nm is the Field tab's default for a projection. Range 0.5 to 100 nm. |
| **View** | Top (x–y) | yes | The projection of the local values, with the controls of the Field and 3D volume tabs: *Top (x–y)* or *Side* ([Definition](#volume-3d-projection-definition)). A pixel of the meta analysis is a pixel of those tabs' maps of the same view and size. |
| **θ** | 0.0° | yes | Only for *Side*: the angle about the z axis, 0° the x–z plane, 90° the y–z plane; the buttons **0°** and **90°** set them. Range 0 to 180°. |
| **Minimum per pixel** (field, PME, PMI, Atom fraction) | 100 each | yes | The ions a pixel needs for a local value of each quantity: ions of both charge states of the pair for the field, all ions for the PME, ranged ions for the PMI and the atom fractions. Applied when the points are drawn: a change computes nothing. Range 1 to 1 000 000. |
| **Pairs** | proposed from the range files | no (in the session) | The charge state pairs whose field and CSR are shown, several at once; every pair found in the range files is computed, so choosing others computes nothing. A warning sign marks a pair with an overlap in one of the range files. |
| **Isotopes of**, **Proposed isotopes** and the isotope boxes | the isotopes the Field tab proposes for each range file | no (in the session) | The pair whose isotopes are set, and whether they are the proposal (the isotopes with the fewest overlapping ions) or the ones ticked beside it, the same for every measurement. Another choice computes that pair again. |

Settings of the plot (beside it; they compute nothing):

| Setting | Default | Remembered | What it does |
|---|---|---|---|
| **x** | Field (V/nm) | yes | The quantity on the x axis: Field (V/nm), PME (%), PME efficiency corrected (%), PMI (%), Mean fragment size (atoms/ion), Atom fraction (decomposed) (at.%), Charge state ratio, Laser pulse energy (pJ), Base temperature (K), Pulse rate (kHz), Detection rate (%), Detection efficiency. Field and CSR are per pair, a series for each pair shown. |
| **y** | PME (%) | yes | The quantity on the y axis, from the same list. |
| **Element** | the first element of the results, alphabetically | no (in the session) | The element of *Atom fraction (decomposed)* on an axis or as the coloring: the elements of the measurements' range files. |
| **Error bars** | on | yes | The errors over events of the means, on both axes (values entered by hand have none). |
| **Caps** | off | yes | Short crossbars at the ends of the error bars, of a fixed size whatever the zoom, on screen and in an export alike; only with **Error bars**. "Export data…" leaves them out (the errors are columns of the means). |
| **Local points** | on | yes | The local values of every measurement as a cloud of points in its color, more transparent the more points it has; only where both axes are field, PME, PMI or an atom fraction. |
| **Local point color** | per measurement | yes | With several pairs shown: the local points in the color of their measurement (the fill of its mean), or *per series* in the color of their pair's series (the outline of its markers and fits). With one pair the points always take the measurement's color, and the choice is off. |
| **Color by** | on, Laser pulse energy (pJ) | yes | Colors the measurements and their local points by a numeric quantity, with a color bar; a measurement without a value is gray, and if none has one each gets its own color. Unticked: a fixed color and marker shape per measurement. |
| **Color scale** | turbo | yes | The color scale: turbo, viridis, plasma, inferno, magma, or managua, the diverging scale of the earlier evaluation script. |
| **Reverse** | off | yes | Runs the color scale the other way round. |
| **Legend** | inside | yes | *inside*: in the corner of the plot with the fewest points; if every corner has some, the y axis grows at the top until the legend covers none. *outside*: beside the plot, right of the color bar, or below the plot where beside would leave it too narrow; a legend too large for *inside* goes there too. An export applies the same rules at its size. |
| **Fits** (linear, quadratic, cubic) | linear | yes | Polynomials fitted to the means of each series ([Fits](#meta-analysis-fits)). |
| **Also to local points** | off | yes | Also fits the pooled local points of all measurements, unweighted. That mixes the scatter within a measurement with the scatter between measurements. |
| **Weighted** | off | yes | Weights the fits to the means with 1/σ² of their y errors; the parameter errors are scaled by χ²/dof. |

Metadata are entered in the table, one column each: Label (the name in the plot), Date, Laser pulse
energy (pJ), Pulse rate (kHz), Base temperature (K), Detection rate (%), Material / specimen,
Instrument, Detection efficiency, Efficiency uncertainty and Notes. A number is typed with a point or
in the program's number format; the efficiency is needed only for the efficiency-corrected PME
([Detection efficiency](#meta-analysis-efficiency)).

<a id="meta-analysis-reading"></a>

### Reading the result

**The table.** One row per measurement. *Status*: *pending* (not computed yet), *done*, *failed*
(the reason in the tooltip), *outdated* (computed with another pixel size or view: compute again to
plot it); "Al ++/+ outdated" means that pair was computed with other isotopes. *Pairs*: the pairs
shown as found in this measurement's range file, with their isotopes; a warning sign says that
another ion of the range file lies on a peak of one of them (details in the tooltip, as in the Field
tab). A result computed before LIME kept the local atom fractions lacks them until it is computed
again; the line under the plot says so.

**The plot.** Each measurement is a **mean value** with error bars: a marker with an outline, filled
with its color — by the quantity of **Color by**, with the color bar on the right, or one color and
marker shape per measurement. Its **local values** are the transparent points around it, in the
same color. Where field or CSR is on an axis, every pair shown is a series of its own: its own marker
shape and outline color, its own fits. The lines are the **fits** — dashed linear, dotted quadratic,
finely dotted cubic. The legend explains these marker types only, in neutral gray ("Mean value",
"Local value", "Polynomial fit", with several pairs the marker shape of each charge state ratio, e.g.
"CSR Al²⁺/Al⁺"); the measurements are told apart by the color bar and named in the legend only
without one. The title is the material when every measurement shown has the same one. A y axis of
PME or PMI starts at 0 and ends a little above the highest point or error bar.

After every computation and for other quantities on the axes the plot shows every point again; after
a zoom, the plot's "A" button or **View All** in its right-click menu does the same. The line below
the plot says how many measurements are plotted and why others are not (not computed, outdated), and
warns when the measurements have different detection efficiencies while PME or PMI is on an axis:
observed PME and PMI are then not comparable ([Detection efficiency](#meta-analysis-efficiency)).

**The fit results.**

| Column | Meaning |
|---|---|
| Data | What was fitted: the means (of a pair, with several), "weighted" if so, or the pooled local points. Where the table is narrow the text is cut short; its tooltip gives it in full. |
| Fit | linear, quadratic or cubic. |
| q | (R²quadratic / R²linear − 1)·sign(p2), for the quadratic ([q](#meta-analysis-q)). |
| Curvature | sign(p2) of the quadratic: convex (+1) or concave (−1). |
| n | Points used. |
| Slope at center | p′(x̄), the slope of the fit at x̄, the mean x of the points it used, with its error, in the unit of p1. |
| Curvature at center | p″(x̄), the second derivative of the fit at x̄, with its error, in the unit of p2; 0 for a straight line. |
| R², adj. R² | The coefficient of determination and its adjustment for the number of parameters; "— (through the points)" for a fit with as many parameters as points. |
| χ²/dof | For a weighted fit. |
| Parameters | p0, p1, … with their errors (scaled by χ²/dof), in the units of the axes named in the header (p1 in %/(V/nm) for PME against field). |
| Note | Why a fit ticked is not given — fewer points than parameters, or x at fewer different values than parameters (all measurements at one laser energy, say) — or what a fit through its points does not say. |

q and the curvature come right after the data and the fit, so that they show without scrolling
beside the plot; the data column gets the room the three leave.

With few measurements a fit says little: a cubic through four means has R² = 1, and the fields of
Kingham's model are about ±15 % absolute ([Limits](#field-limits)), so compare fields of the same
element.

<a id="meta-analysis-method"></a>

### Method details

The page "Meta analysis" above the dataset list compares measurements of a series (for example
different laser pulse energies): mean values against each other or against what was entered by
hand, the local values of every measurement as point clouds, and fits across the measurements. It
replaces exporting maps from several datasets and fitting them in a script of one's own. Code:
`analysis.compare` (extraction, values, fits), `io.compare_session` (the session file),
`app.meta_analysis_view`; reference in plain NumPy: `reference.compare`.

<a id="meta-analysis-results"></a>

#### One result per measurement

Each measurement is read, reduced to its result (`compare.extract`) and dropped; the datasets of a
series are never in memory together. The result holds:

- **Mean values**, each exactly the value the dataset's own tab shows, from the same function:
  PME over all ions (`multiplicity_statistics`, [The three variants](#multiplicity-variants)), PMI, mean fragment size and atom
  fractions of the decomposed composition over ranged ions ([PMI, the share of molecular ions](#composition-pmi); the plot offers
  them as "Atom fraction (decomposed)" of the element chosen under "Element", in at.%), and the field of the
  whole measurement from **every** charge state pair of its range file (the Field tab's one-bin
  `field_map`, [Field: method details](#field-method)), each with its error over events ([Statistics: errors over events](#statistics)). The observed
  multiplicity distribution is kept as well, for the efficiency-corrected PME ([Meta analysis: detection efficiency](#meta-analysis-efficiency)).
- **Local counts** on the pixels of a projection ([Projections: top and side views](#volume-3d-projections)) of a pixel size common to all
  measurements (default 5 nm, the Field tab's default for a projection): ions and ions of multiple
  events, ranged and molecular ions, the atoms of every element in the ranged ions
  (`atom_map_counts`: every ranged ion adds the atoms of its species, by the rule of
  `atomic_composition`, so the pixels add up to the measurement's atom counts exactly), and for every
  pair the ions of both charge states and the field per pixel with its error (`PairField`). The
  projection is chosen under "View" with the controls of the Field and 3D volume tabs: the top view
  (x–y, every ion summed along z) or a side view at the angle θ about z (every ion summed along
  w = −x·sin θ + y·cos θ onto the plane of u = x·cos θ + y·sin θ and z; θ = 0° the x–z plane, 90°
  the y–z plane), `ExtractionSettings.projection`. The grid is `projection_edges`, the one of the
  Field tab's map and of the 3D volume tab's 2D map of the same view and pixel size, so every local
  value is the value of a pixel those maps show. Another view or pixel size marks the results
  outdated until they are computed again. The field per pixel is extracted without a minimum
  occupancy; the minimum of each quantity (field: ions of both charge states, default the Field
  tab's 100; PME: ions; PMI and atom fraction: ranged ions; default 100 each) is applied when a value
  is used (`local_values`), so it can be changed without reading the files again.

Every pair `charge_state_pairs` finds in a measurement's range file is extracted, with the isotopes
the Field tab proposes for that file (the fewest overlapping ions), or those chosen by hand for that
pair, the same for every measurement (`ExtractionSettings.isotopes`). The pairs shown are chosen in
the page, several at once; since every pair is kept, choosing others computes nothing. A choice of
isotopes concerns only its pair: that pair's field is computed again alone (`extract_fields`, on the
grid of the result), the rest of the result stays. A pair with nothing left on the chosen isotopes
has an error of its own (`PairField.error`); a range file without a pair has no field of it, which
is no failure of the measurement. The range file is used as read: a species deselected in the
dataset list does not apply here (the files are read anew, independent of the loaded datasets).

All pairs in one pass (`analysis.field.charge_state_ratios_for_pairs`): every block of whole events
is read and assigned to the ranges once, the bins of the whole measurement and of the top view are
computed once, then each pair counts its own ions; every (pair, binning) ratio is combined in block
order like the binnings of one pair, so each pair's field is bit for bit what the
Field tab computes for it alone (tests on a synthetic dataset with three pairs, and also checked on
measured data). One pass for all pairs takes less time and memory than a pass for each pair.

Time and memory: the extraction runs the functions of the tabs one after the other on the
memory-mapped file; besides what those need it keeps 2 bytes per ion for the species. A session of
ten measurements takes a few hundred kilobytes (5 nm pixels): the maps are small, the means a few
numbers; each pair adds four maps of the grid (a few tens of kilobytes per pair at 5 nm for a large
dataset).

<a id="meta-analysis-fits"></a>

#### Fits

Polynomials of degree 1 to 3, p0 + p1·x + p2·x² + p3·x³, by linear least squares
(`compare.poly_fit`). The fit is solved in the centered and scaled variable t = (x − c)/s, c the
mean of the x used and s their largest distance from it, so that the columns 1, t, t², t³ lie
between −1 and 1, and its coefficients and their covariance are carried back to x (binomial
expansion of (x − c)ᵏ); the curve is drawn from t. Solved in x itself, the columns 1, x, x², x³ of
a field around 20 V/nm that varies little are nearly parallel: a quadratic to fields of
23.6673 ± 2·10⁻⁸ V/nm lost its minimum (R² below the straight line's). Where x varies little, the
coefficients in x are large (p2 of the order of 10¹⁴ in that case) without being wrong: they are the
least-squares curve's. An iterative fit (`scipy.optimize.curve_fit`) of a model linear in its
parameters converges to the same solution when it converges; with x far from 0 and a narrow range
of x the iteration can stop short of the minimum (seen in the study that prepared this page, study
not yet published). The linear solution has no such failure.

A fit that is not determined is not given; the fit table says why in its "Note" column, and so do
the exported fit results and the plot parameters: fewer points than parameters (a cubic needs four
measurements), or x at fewer different values than parameters (a straight line through
measurements of the same laser energy, or of the same field to the last digit, is not determined).
No curve is drawn for it.

- **Unweighted** (the default): every mean counts the same. The covariance of the parameters is
  (XᵀX)⁻¹ · χ²/dof, χ² the sum of squared residuals and dof = n − (k + 1).
- **Weighted**: w = 1/σ² of the y errors; the covariance is (XᵀWX)⁻¹ · χ²/dof, the errors of y
  taken as relative, not absolute (`curve_fit` without `absolute_sigma`). The measurements of a
  series can scatter far more than their counting errors (χ²/dof far above 1); with absolute errors the parameter errors would be
  far too small, and the fit follows the largest dataset, whose error is the smallest. χ²/dof is
  shown.
- Errors of x are not used.
- **R²** = 1 − Σw(y − f)² / Σw(y − ȳ_w)², ȳ_w the weighted mean (w = 1 unweighted), and the
  adjusted R² = 1 − (1 − R²)(n − 1)/dof, which penalizes the extra parameters. With as many
  parameters as points (dof = 0) the curve goes through the points: R², adjusted R², the errors
  and q are not given (the note says so). A cubic through four means always has R² = 1; on few measurements a fit
  with one degree of freedom says little.
- **Fits to the local points** pool the pixels of all measurements, unweighted (a pixel has no
  error of its PME or PMI). They mix the scatter within a measurement (over the specimen) with the
  scatter between measurements, and local field and local PME both depend on the position on the
  specimen (center against rim), not only on each other.
- **Units**: PME, PMI and the efficiency-corrected PME are fitted as shown, in % (the session and
  the extraction keep fractions; `Quantity.factor`). The parameters then carry the units of the axes:
  p0 in the unit of y, p_k in that of y per x to the k-th (e.g. p1 in %/(V/nm)); the fit table, its
  export and the plot parameters name them. R², the adjusted R², χ²/dof and q do not depend on the
  scale of y.
- **Slope and curvature at the center**: p′(x̄) and p″(x̄) at x̄, the mean x of the points the fit used
  (also of the local points, for a fit to them). The fit is solved in t = (x − x̄)/s, so they are
  c1/s and 2c2/s² of its coefficients c_k in t, and their errors those of c1 and c2 divided by s and
  s²/2 (the covariance scaled as the parameters'). They say what the fit does where the measurements
  are; p1 and p2 in x describe the curve at x = 0, mostly far outside the data. Without errors for a
  fit through its points.

<a id="meta-analysis-q"></a>

#### The measure q

q = (R²quadratic / R²linear − 1) · sign(p2)

measures how much the quadratic improves on the straight line, with the sign of its curvature:
positive where the parabola bends up (convex), negative where it bends down (`compare.q_value`).
R²quadratic ≥ R²linear always (nested models), so the factor before the sign is never negative; for
R²linear ≤ 0 (no linear trend) q is not defined. The curvature, sign(p2), is also given in a column
of its own (`compare.curvature_sign`), and the slope and curvature at the center of the data say how
steep and how bent the fit is where the measurements are.

The measure comes from an earlier evaluation script, which gave q = (R²quadratic / R²linear − 1) ·
sign(b) for its quadratic a·(b·x + c·x²) + d. That form has four parameters for a curve of three:
only a·b = p1, a·c = p2 and d = p0 are determined, and a and b can change sign together without
changing the curve. Which sign b got depended on the starting point of the iteration: in that study
the same curve gave q of the same size and opposite sign from two starting points. Taken with a
positive, sign(b) is sign(p1), the slope of the parabola at x = 0. **The original evaluation
script and the development versions of LIME before 0.22 took that sign.** For x far from 0 (a field of 20 V/nm) it is the slope
far outside the data, and it turns over with a shift of every x by a constant; sign(p2) does not.
The size of q is the same either way: q of the script or of such a version differs from today's at
most in its sign.

<a id="meta-analysis-efficiency"></a>

#### Detection efficiency

Observed multiplicity is the binomially thinned true one; PME and PMI of measurements with
different detection efficiency are not comparable without correction. "PME, efficiency corrected"
corrects each measurement with the efficiency (and its uncertainty) entered for it
(`compare.corrected_pme`, the correction of [Correction for the detection efficiency](#multiplicity-efficiency-correction) with n_max the largest observed
multiplicity), a lower bound of the effect since dead time loses ions of one event jointly. PMI and
the local values are not corrected. The exported plot records the efficiency of every measurement.

<a id="meta-analysis-session-file"></a>

#### Session file

`.limecompare`, a ZIP archive: `session.json` (format, version, the LIME version and commit, the settings,
the minimum occupancies, the plot's choices, and per measurement its files, metadata, means,
composition and the settings it was extracted with) and `measurements/<id>.npz` (the local counts
and the multiplicity distribution). No dataset is stored. Files are kept with the absolute path and
the path relative to the session file, so a folder moved together with its session is found
again. A file that cannot be read is refused with a message naming it and the reason (not a
session, a newer or unknown version, damaged or incomplete); the page keeps what it showed. Metadata are
entered by hand (an .epos file holds none); the date is proposed from the file's modification time.
The exported table of measurements gives PME and PMI with their errors in % (`PME [%]`, ...),
and for each pair shown its isotopes, the overlap flag, field and CSR with both errors, the counts of
both peaks and the reason of a failure, in columns named after the pair ("Al ++/+ field [V/nm]",
...).

Version 2 keeps the field of every pair per measurement (`fields` in `session.json`,
the arrays `pair<k>_...` in its NPZ) and the isotopes chosen by hand per pair. A file of version 1
(one pair for all measurements, its field among the means and maps) is read as results with
that pair's field only, shown in the plot; the other pairs of a range file count as not yet
computed and are computed alone when the files are found.

Version 3 adds the projection of the local values (`settings.projection`: view and θ; per result
`projection_view` and `projection_theta` among the settings it was extracted with), the local atoms
of every element (`elements` in `session.json`, the array `atoms` in the NPZ) and the minimum
occupancy of a local atom fraction. A file of version 2 or 1 is read with the top view and results
without local atoms: they are shown as before, their local atom fractions are missing, and
"Compute" computes them again when the files are found.

The commit of the LIME that saved a session (`lime_commit`) is recorded since LIME 0.23; it is a new
key, not a new version, and a file without it (versions 1 to 3 of earlier releases) is read as before.

A `.limecompare` file written before version 1 by the study scripts of the development (not by
LIME's window) also says version 1 but is built differently
(`maps/<id>.npz`, no multiplicity distribution). It cannot be opened: add the measurements again.

<a id="meta-analysis-plot"></a>

#### Plot

Where field or CSR is on an axis, each pair shown is a series of its own, as each field series of
the earlier script: its own marker shape and outline color (Okabe-Ito, the order per plot theme for
contrast with the background), its own fits and its own legend entry ("CSR Al²⁺/Al⁺", the element
and charges without the isotopes); the fill stays that of the measurement (the laser energy, or its
own color), and so do its local points. A color by field or CSR follows the first pair shown. With
one pair the plot is as before (marker shape per measurement when colored per measurement).

The plot follows the earlier evaluation script where pyqtgraph allows: axes labeled "Field
[V/nm]", "PME [%]"; a y axis of PME or PMI from 0 to 5 % above the highest mean, error bar or local
point (below 0 only if a point lies there; the script's fixed 0–100 % left most of the plot empty);
linear fits dashed, quadratic dotted, cubic finely dotted; means with a rim; colors by the laser
energy by default ("laser energy [pJ]" on the color bar; if no measurement has one, a color per
measurement); the material as title when every measurement shown has the same. The legend
explains the marker types only, in neutral gray: an outlined marker is a mean value, a transparent
one a local value, a line a polynomial fit (one entry per degree if several are drawn, and one for
the fits to the local points), and with several pairs each marker shape is named by its charge
state ratio. The measurements are told apart by the color bar; only without one (colored per
measurement) does the legend name them. The peaks each pair's field comes from are listed in the
exported plot's parameters ("Peaks"; per group of measurements if their range files give other
isotopes) and in the Pairs column of the table. "Legend: inside" (the default) puts the legend into
the corner with the fewest points and points of the fit curves under it; if every corner has one,
the y axis grows at the top until the legend fits above the highest point, so it covers no data
(in two columns when one would take more than half the plot's height, up to three where that is
what fits). A legend that cannot stand inside without covering data — wider than the plot area, or
higher than 80 % of it with the room to be made — is placed as outside. "Legend: outside" puts it
beside the plot, right of the color bar (in two columns when one would be taller than the plot), or,
where the plot area would keep less than 35 % of the figure's width, in a row below the plot, set
tighter and in as many columns as fit. An export applies the same rules at its own size and fonts,
so a small export may put a legend below the plot that stands inside on screen. Where the legend is
too large even there, it is cut off at the bottom of the figure (the plot area keeps 20 % of the
height) and the export dialog says so; a larger frame, a smaller font or the dialog's "Legend" left
unticked help. After every computation, for another quantity on an axis
and whenever the measurements in the plot change, the plot shows all points again (`view_all`), as a
zoom or pan turns pyqtgraph's own automatic range off for good; so do the plot's "A" button and "View
All" in its context menu, with the same y axis and the legend's room.

<a id="meta-analysis-validation"></a>

#### Validation

On a synthetic dataset small enough to count by hand (two pixels with known numbers of ions of
both charge states, of multiple events and of molecular ions), every mean and every local count
([test_issue114_meta.py](../tests/test_issue114_meta.py), [test_compare.py](../tests/test_compare.py)). On measured data,
the study that prepared this page (study not yet published) drove the tabs Field and 3D volume offscreen, exported their maps with "Export
data…" and their mean values, and compared them with the extraction's means and local values, pixel
for pixel; `analysis.compare` gives the prototype's results to the bit
([test_compare.py](../tests/test_compare.py)), and the page those of `compare.extract` on the same files
([test_meta_analysis_view.py](../tests/test_meta_analysis_view.py)). The fits agree with `numpy.polyfit` to 1e-9 relative, with
`curve_fit` where it converges (also on the study's series, for the fits where the script's
`curve_fit` reached the minimum), with the normal equations of `reference.compare`, on
well-conditioned data with the fit solved in x itself to 10⁻¹⁰ relative, and on x close together
far from 0 with the exact least-squares solution in rational arithmetic. The field of
every pair: on a synthetic dataset with three pairs (two sharing a range) every pair's
mean and map equal `field_map` and `field_projection_map` of that pair alone, to the bit, also on
several threads, and a pair computed again alone equals the full extraction
([test_compare_pairs.py](../tests/test_compare_pairs.py)); a session of version 1 is read with its pair
([compare_session_v1.limecompare](../tests/reference/compare_session_v1.limecompare), written by the code of version 1),
and one of version 2 without local atoms
([compare_session_v2.limecompare](../tests/reference/compare_session_v2.limecompare), written by the code of version 2).
The local values of a side view equal, pixel for pixel, the Field tab's map and the 3D volume tab's
2D map of PME and PMI driven to the same side view, pixel size and minimum occupancy
([test_meta_side_projection.py](../tests/test_meta_side_projection.py)); on the synthetic dataset
the local atoms of each pixel are the hand counts, add up to `atomic_composition`'s counts, and the
mean atom fractions equal those of the Composition tab's own worker to the bit
([test_compare.py](../tests/test_compare.py), [test_meta_analysis_view.py](../tests/test_meta_analysis_view.py)).

<a id="meta-analysis-export"></a>

### Export

- **Export plot…** (the button in the plot's top right corner, or a right click): the plot as PNG,
  SVG or PDF, with the legend placed as on screen ([Exporting plots](#getting-started-export)). The
  parameters record the pairs and their isotopes ("Peaks": the peaks each pair's field comes from,
  per group of measurements if their range files give other isotopes), the pixel size and view, the
  minimum occupancies, the quantities on the axes (with the element of an atom fraction), error bars,
  local points, coloring and color scale, legend, the fits ticked and their options, every
  measurement shown with its files, the detection efficiency of each, and every fit with its
  parameters, R² and q, or why it is not given.
- **Export data…** (same menus): the points of the plot as CSV, standard or "CSV for Excel (German
  locale)" ([Exporting the data](#export-data)), in long format: `series` names the measurement, the
  means or local points and the pair; `x`, `y`, and the errors of the means.
- **Export table…** (above the table): the table of measurements as CSV, both kinds, with the
  parameters as comment lines ([Tables and surfaces](#export-tables)): the metadata, the files and
  the status of every measurement, its means with their errors (PME and PMI in %, `PME [%]`,
  `PME error [%]`, …), the counts it rests on, the atom fractions of every element
  (`Atom fraction <element>`), and for each pair shown its isotopes, the overlap flag, field and CSR
  with both errors and the counts of both peaks, in columns named after the pair
  ("Al ++/+ field [V/nm]", …).
- **Export fit parameters…** (below the plot's controls): the fit results as CSV, both kinds:
  `Data`, `Series`, `Fit`, `Points`, `Weighted`, `Through points`, the parameters and their errors
  with their units (`p1 [%/(V/nm)]`), `R2`, `Adjusted R2`, `Reduced chi2`, `q`, `Curvature`,
  `Center x` (x̄, in the unit of x) with `Slope at center` and `Curvature at center` and their errors
  (`… error`) in the units of p1 and p2, and `Note`. The plot's parameters give the same per fit ("at the center x̄ =
  …").
- **Save session…** keeps everything to continue later ([Session file](#meta-analysis-session-file));
  it is no export of results, but the session file can be read without LIME (a ZIP of JSON and NumPy
  files).

<a id="statistics"></a>

## Appendix A. Statistics: errors over events

<a id="statistics-events"></a>

### Why the binomial formula is not sufficient

For a fraction $\hat p = K/n$ the binomial distribution gives the standard
error

$$\mathrm{SE}(\hat p) = \sqrt{\frac{p(1-p)}{n}}.$$

This formula presupposes **independent draws**. With multiple-event data that is
violated: ions of the same event are correlated. They originate from the
same place on the specimen, saw the same field strength and often belong to a
common decay process. This very correlation is the subject of the
measurement.

The effective sample size therefore lies closer to the number of events than
to the number of ions. It is quantified by the design effect ([Kish 1965](#ref-kish-1965))

$$\mathrm{DEFF} \approx 1 + (m_{\mathrm{eff}} - 1) \cdot \rho,$$

with $\rho$ the intraclass correlation and

$$m_{\mathrm{eff}} = \frac{\sum_e m_e^2}{\sum_e m_e}.$$

**Important:** $m_{\mathrm{eff}}$ is not the mean event size but the
ion-weighted one. Large events contain many ions and dominate the sum
although they are rare: in a measurement with a mean event size of
$\bar m \approx 1.9$, $m_{\mathrm{eff}}$ can be above 3. Confusing the two
halves the correction.

For a fraction $p = 0.9$ over $n = 10^6$ ions, with $m_{\mathrm{eff}} = 3.2$:

| Assumption | DEFF | Standard error |
|---|---|---|
| Independent (binomial) | 1.00 | 0.0300 percentage points |
| $\rho = 0.1$ | 1.22 | 0.0331 |
| $\rho = 0.3$ | 1.66 | 0.0387 |
| $\rho = 0.6$ | 2.32 | 0.0457 |
| $\rho = 1$ (extreme case) | 3.20 | 0.0537 |

For the PME and the PMI, $\rho$ is positive — the ions of an event belong
together to the class "multiple event" or tend together to molecular ions —,
and the true error is larger than the binomial one. **This does not hold in
general, however.** The intraclass correlation can also be negative, down to
$-1/(m-1)$: if two elements preferentially evaporate together in one event,
their fractions balance each other within the event, and the error of an
element fraction is *smaller* than the binomial one, possibly by a large factor
([Local fractions and composition](#statistics-local)). The binomial formula is
thus not even usable as a bound; the direction of the deviation depends on
the quantity.

Therefore all reported fractions calculate their errors
over events: the global PME ([Errors of the PME, the counts and the corrected PME](#multiplicity-errors)) as well as the local PME and
concentration errors, the PMI, the mean fragment size and the atomic fractions
([Local fractions and composition](#statistics-local)).

<a id="statistics-procedures"></a>

### Two correct procedures

**Cluster bootstrap over events** ([Davison & Hinkley 1997](#ref-davison-1997)). Instead of single ions, whole events are
drawn with replacement; a drawn event brings all its ions along. This
preserves the correlation structure, and $\rho$ need not be known. Numerator
and denominator must be formed anew in every repetition, since this is a
ratio estimator.

A bootstrap over single ions, in contrast, reproduces the binomial formula
exactly and gains nothing. The bootstrap is better than a formula only if
the unit of drawing corresponds to the repetition unit of the experiment —
here the pulse, not the ion.

**Linearized variance** ([Cochran 1977](#ref-cochran-1977)). For ratio estimators over clusters there is a
closed formula that achieves the same:

$$\widehat{\operatorname{Var}}(\hat p)
= \frac{n_E}{(n_E - 1) \cdot A^2}\sum_{e}\bigl(M_e - \hat p \cdot A_e\bigr)^2,$$

with $M_e$ and $A_e$ the counts in event $e$, $A$ the total number and
$n_E$ the number of events. The expression $M_e - \hat p A_e$ is the
residual of an event: the formula directly measures the variability
*between* events, which is exactly what the binomial formula ignores.

It is deterministic, calculated in one line, and suitable for productive
use; the bootstrap is suitable as an independent cross-check, because the
two procedures take entirely different paths.

A simulation with known intraclass correlation confirms both (standard
errors in percentage points, 200 000 events):

| $\rho$ | true | binomial | cluster bootstrap | linearized |
|---|---|---|---|---|
| 0.0 | 0.0418 | 0.0412 | 0.0419 | 0.0413 |
| 0.3 | 0.0484 | 0.0416 | 0.0463 | 0.0477 |
| 0.6 | 0.0520 | 0.0412 | 0.0520 | 0.0522 |

Without correlation all four agree — the binomial formula is then not wrong
but the special case.

<a id="statistics-range-boundaries"></a>

### What actually dominates

With over a million ions the counting error is negligible in every variant:
the difference between the rows of the table above changes no conclusion.

The dominating uncertainty is the **range boundaries**. When a sizeable share
of the ions is unranged (a fifth is not unusual), that share depends on
decisions about peak flanks; a shift by a few hundredths of a dalton moves
thousands of ions between "ranged" and "unranged". An honest error statement
would estimate this contribution by calculating the figure several times with
systematically varied range boundaries. This is not yet implemented.

<a id="statistics-local"></a>

### Local fractions and composition

The same method as in [Errors of the PME, the counts and the corrected PME](#multiplicity-errors) applies to every fraction the package
reports, and to each bin or voxel individually. All places use one common
function, `lime_apt.analysis.event_ratio.ratio_over_events`; the global PME
from [Errors of the PME, the counts and the corrected PME](#multiplicity-errors) is also the special case with a single bin.

**Formula.** Every ion $i$ contributes a numerator weight $Z_i$ and a
denominator weight $N_i$ and lies in a bin $b$. The contributions of an
event $e$ to bin $b$ are restricted to its ions *in this bin*,
$Z_{eb} = \sum_{i \in e,b} Z_i$ and $N_{eb} = \sum_{i \in e,b} N_i$. With
$p_b = \sum_e Z_{eb} / \sum_e N_{eb}$ and $n_b$ the number of events with a
contribution in the bin,

$$\operatorname{Var}(p_b) = \frac{n_b}{n_b - 1} \cdot
\frac{\sum_e \bigl(Z_{eb} - p_b N_{eb}\bigr)^2}{\bigl(\sum_e N_{eb}\bigr)^2}.$$

An event whose ions fall into two bins contributes to both with the
respective part. For a bin with fewer than two contributing events the error
is not defined (NaN). The error of a count $\sum_e Z_{eb}$ is
$\sqrt{\sum_e Z_{eb}^2}$ (like $m\sqrt{N_m}$ in [Errors of the PME, the counts and the corrected PME](#multiplicity-errors)).

**The individual quantities and their weights.**

| Quantity | Function | Bin | $Z_i$ | $N_i$ |
|---|---|---|---|---|
| local PME over a quantity | `multiplicity_profile_by_field` | value of the quantity | 1 if multiplicity > 1 | 1 |
| PME proxigram | `multiplicity_proxigram` | distance to the plane | 1 if multiplicity > 1 | 1 |
| concentration proxigram | `concentration_proxigram` | distance to the plane | 1 if target species | 1 for ranged ions |
| local PME per voxel | `multiplicity_volume` (`pme_err_volume`) | voxel | 1 if multiplicity > 1 | 1 (for a selection, [The three variants](#multiplicity-variants): 1 for the selected ions, the others in no bin) |
| PMI | `molecular_ion_fraction` | one | 1 if molecular ion | 1 for ranged ions |
| mean fragment size | `mean_fragment_size` | one | atoms of the ion | 1 for ranged ions |
| atomic fraction of an element | `atomic_composition` | one | atoms of this element in the ion | all atoms of the ion |

The only weights are the atom counts per ion for fragment size and atomic
fraction. Because the event is the unit, the error there captures both
correlations: between the ions of an event and between the atoms of a
molecular ion, which arrive together. Smoothing, interpolation and
delocalization enter no error statement: only the field through which the
isosurface is laid is smoothed, and only the display of the volume is
interpolated. The local PME per voxel is calculated in the package
(`pme_err_volume`, when `multiplicity_volume` receives the event numbers),
but displayed by no view; the views therefore do not pass the event numbers
there. The profile of the PME volume view (`multiplicity_profile`) is a mean
over voxel PME values and still carries no error.

**Run time.** With the error volume `multiplicity_volume` takes a few times as long as
without it, about a second on a dataset of a few million ions; the proxigram with errors about as
long.

**Check: simulation.** [test_local_errors.py](../tests/test_local_errors.py) generates 400 synthetic
datasets each with event structure: events at random locations with a
location-dependent multiple fraction, ions scattered around the event
location (so that an event occasionally falls into two 1-nm bins), species
correlated within an event. Over ten seeds the ratio of analytical error to
spread across the datasets lay between 0.92 and 1.09 for each of the nine
inner bins of profile, proxigram, concentration proxigram and voxel (spread
of the method itself 0.036), and between 0.95 and 1.07 for PMI, molecular
ion count, fragment size and atomic fraction; the binomial error came to
0.71 to 0.95, on average 0.82.

**Check: bootstrap over events on measured data.** The errors over events of the profiles, the
proxigram and the voxels were also checked against a bootstrap over events on measured data. Per
voxel the errors over events and binomial differ less than per bin, because the ions of an event
often fall into different voxels.

For the composition (PMI, mean fragment size, atomic fractions) the error over
events was also checked against the bootstrap on measured data. The count of molecular ions has
the error $\sqrt{\sum_e Z_e^2}$ instead of $\sqrt{N}$, larger the more molecular ions the events
hold. The atomic fractions show the case of
negative correlation from [Why the binomial formula is not sufficient](#statistics-events): where elements occur in fixed ratios in
the molecular ions and events, or preferentially evaporate together, the
error over events is smaller than the binomial one.

<a id="controls"></a>

## Appendix B. Control groups: event mixing

A recurring pattern in this package: an observed distribution is set against
an artificially generated, uncorrelated comparison distribution
([Kopylov 1974](#ref-kopylov-1974); [Saxey 2011](#ref-saxey-2011)). This removes
everything that follows from the marginal distributions alone, and what
remains is the actual correlation.

<a id="controls-random-positions"></a>

### Why random positions

The ions of an event are sorted by time of flight
in the `.epos`, that is roughly by mass. The real pair $(k, l)$ of a double
event is therefore (lighter ion, heavier ion): an order statistic of two
independent draws, not two independent draws. If the control keeps the
positions $k$ and $l$, it adopts this sorting and is thereby shifted
systematically. Only a random position on both sides yields two independent
ions of the right multiplicity, and that is exactly an unordered real pair
of independent ions. Until this change $g(r)$ used the fixed positions $k/l$.

Checked with a null test: synthetic data without any correlation, with the
event sizes of a measured dataset and two species A and B. Each ion is drawn
independently, the species mix depends on the multiplicity (double 60 % A,
40 % B; from triple on 40/60), the detector position on the species (A
somewhat wider), and within each event the ions are sorted by mass. A correct
control must here give $g = 1$ within the error bars and a Saxey significance
like standard normal noise. Four controls were compared, each for the same
real pairs and with 5 seeds:

- **A**: the earlier Saxey control, random ions from multiple events within
  1000 events, without the same multiplicity;
- **B**: event mixing with fixed positions $k/l$ ($W = 100$), the previous
  $g(r)$ control;
- **C**: like B, only the position in the partner event random;
- **D**: like B, random position on both sides, the current control.

| Null test | A | B | C | D |
|---|---|---|---|---|
| Saxey, A²⁺ × A²⁺ [σ] | −7.6 | +98.5 | −99.4 | **+0.2** |
| Saxey, A²⁺ × B²⁺ [σ] | −0.7 | −23.8 | −24.9 | **+0.3** |
| Saxey, B²⁺ × B²⁺ [σ] | +9.5 | +9.0 | +23.8 | **+0.7** |
| Saxey, two isotopes of B²⁺ [σ] | +6.4 | +11.6 | +33.5 | **+1.0** |
| Saxey, pixels with $\lvert\sigma\rvert \gt 3$ (expected ~0.3 %) | 18 % | 71 % | 85 % | **0 %** |
| Saxey, spread of the pixel values (expected ~1) | 2.7 | 15.8 | 19.1 | **0.79** |
| $g(r)$, bins with $\lvert g - 1\rvert$ > 3 error bars | 0.4 % | 0.7 % | 4.1 % | **0.4 %** |

The Saxey rows of this table were calculated with a single mix, the then
variance $O + E$ ([The correlation-normalized histogram](#saxey-normalized)) and node values as the mean over the seeds, the
$g(r)$ row with ten mixes and bins from 50 real pairs. Only D passes both
parts. B passes the $g(r)$ part within the noise, but on real data it can deviate
from D at small distances ([Pair correlation: interpretation](#pair-correlation-interpretation)), from structure
the synthetic data do not have, for example hit patterns that depend on the
arrival order, or the dead time. D is the construction that, for independent
ions, is correct independently of such an order dependence. A small version
of this null test runs as a regression test ([test_control_null.py](../tests/test_control_null.py));
with control B or A its Saxey part fails. There is no reference
implementation of any of the controls elsewhere; the null test is the
validation.

<a id="controls-time-window"></a>

### Time window

Over a measurement lasting several hours, the hit position
on the detector drifts: the specimen becomes blunter, the voltage is readjusted,
the field changes its shape. A control that draws partners from the whole
dataset contains this drift and is therefore too wide; $g(r)$ is
overestimated at small distances. The real pairs do not have this problem,
since they come from the same pulse. That is why the control draws its
partners from a window of neighboring events.

The window now counts multiple events, no longer all events. The default is
$W = 100$ multiple events. With 12 % multiple events, for example, this
corresponds in time to about 860 events in total. A multiple event of a
multiplicity that is rare in its window, mostly a large one, can remain without
a partner there.
Even $W = 1000$ would find hardly any partners for $m \ge 5$, but would
increase the drift risk tenfold.

<a id="export"></a>

## Appendix C. Export in detail

<a id="export-units"></a>

### Units and sizes

The plot is laid out in points: one unit of the scene is 1 pt, a plot 120 mm
wide is 340 units wide. Fonts are set in these units, so a 9 pt font is 9 pt on
paper at any resolution. pyqtgraph's pens are cosmetic, their width is in
device pixels whatever the transform; a line width in pt is therefore converted
with the resolution of the device, `width_px = width_on_screen *
line_width_pt * dpi / 72`. Every data line — a curve, a bar outline, an
error bar — is exactly the chosen width, whatever its width on screen: the
corrected multiplicity series, 2 px on screen beside the observed one at 1 px,
is as wide as that in print. Grid, frame, guide lines and the other drawing
aids keep their proportion (a 1 px line becomes a line of the chosen width, a
2 px line twice that); scatter markers scale the same way (a 7 px marker is
7 pt at a line width of 1 pt). Bars have sharp (mitered) corners in an export. A test measures a 1 pt line at
150 and at 600 dpi: relative to the image width it is equally thick, 1/72 inch.

All devices are painted at the logical resolution of a `QPicture` (96 dpi).
pyqtgraph draws its axes through a cached `QPicture`, and Qt rescales a
picture's fonts and coordinates when it is played onto a device of another
logical resolution: painted onto a 300 dpi image, the axis lines stood a factor
of about three off and the tick labels were three times too large. The chosen
resolution therefore only sets the number of pixels of a PNG (and the
resolution stored in it); SVG and PDF are vector files.

Text in an export is set in Calibri by default (field "Font" of the dialog, any
installed font): axis labels, tick labels, legends, color bars, the species
names of the matrices and the labels of the 3D views; the screen keeps the
system font. Where the chosen font is not installed the export takes Calibri,
and without Calibri Carlito, which comes with LIME (SIL Open Font License) and
has Calibri's letter widths, so a figure has the same layout with either. A PDF
embeds the font as a subset; an SVG names it as `font-family="Calibri, Carlito,
sans-serif"`, so a program without Calibri shows Carlito or, without both, a
sans-serif font. The parameters record the font used under [Export] (`font`).

The dialog's check box "Legend" leaves the legend of a plot out: the legends inside or beside a
plot (multiplicity, pair correlation, decay channels, split events, meta analysis) and the one the
export of the field course writes above the plot. The axis ranges stay as shown, so room that a
tab made for its legend at the top (multiplicity, meta analysis) stays empty. The parameters
record `legend = on` or `legend = off` under [Export] for a plot that has a legend, and nothing
for the others, which are exported the same either way. A legend keeps its font size: where it is
wider or higher than the plot area of a small frame, it can run over the plot or be cut off. The
multiplicity chart wraps and tightens its legend ([Multiplicity](#multiplicity)) and the meta
analysis places it elsewhere ([Meta analysis](#meta-analysis)); where that is not enough, the
export dialog says so.

Plots with a square plot area — the Saxey histogram, the field map and the
co-evaporation and succession matrices — are fitted into the frame set, like
a 3D figure: the page has the width and height set, the plot area
is the largest square that fits with the axes, the species names and the color
bar around it, and the figure is centered on the page; the rest stays empty.
What surrounds the plot area depends on its size, since the names below a
matrix turn by 45 or 90 degrees where they no longer fit side by side, so the
side is found by iteration, each step with the largest surround seen so far.
The figure is what is painted — the empty strip a color bar keeps beyond its
labels does not count — and includes the names that reach beyond the plot's
own box (a turned name at the first column reaches left of the axis); the whole
page is rendered, so none is cut off. The parameters record the area the figure
occupies ("occupied width" and "occupied height" under [Export]), and the
dialog states it. Where the frame leaves less than a line of text per name
beside a matrix, the names overlap; the dialog then says the frame is too
small (the screen keeps the matrix larger than that) and names the
smallest frame that fits at the font size set, in whole millimeters rounded up
("needs at least 95 × 95 mm at 9 pt"): the figure laid out with the plot area
at which neighboring names are a line of text apart. The font is never made
smaller to fit. The frame of these plots is square by default: the height
follows the width until it is set by hand, and a height set to the width
follows it again. The height set for them is remembered apart from the height
of the other plots, so a frame set for a spectrum does not change the
matrices' (and the other way round); the width is shared. The
co-evaporation matrix keeps the range asked for (the matrix and its padding)
rather than the wider one the screen's aspect made of it with its locked
aspect ratio, so its cells are square and the matrix fills the plot area. The
height of these plots used to follow from the width, and the co-evaporation
matrix came out flattened or with a page height of a few millimeters: a
handler of the view resized the widget in the middle of the export.

Maps (image items) are embedded as rasters in SVG and PDF, unsmoothed and
losslessly: Qt's PDF engine embeds an image as JPEG whenever that is smaller,
which alters the colors of a map and with them the data shown (seen on the
field map, whose empty bins came out in several grays), so the export asks for
lossless images. Axes, lines and text stay vectors. Qt writes cosmetic pens to SVG as
`vector-effect="non-scaling-stroke"`, a width in screen units that some
programs ignore; the export rewrites them as ordinary strokes of the same
width. The 3D views export the framebuffer of the GL view — the on-screen
rendering at its resolution, whatever DPI is chosen; the dialog states the
resulting resolution — with the axis labels or scale bar drawn on it as text
and the color bar beside it, as PNG or PDF. The image is cut to its content:
the bounding box of everything that is not background (volume, axis cross,
labels, scale bar) plus a margin of half a line of text, so the figure's
proportions follow from the shape of the sample, not from the window. Width and
height of the page are the ones set: the cut image and its color bar, as high as
the image, are fitted into them without distortion — as wide as the page
allows, narrower where the height binds — and centered. The labels keep their
size in pt, so the image's proportions change slightly with the scale; the
widest image that fits is found by bisection. The color bar's box reaches
beyond its labels (pyqtgraph keeps room for wider ones); that empty strip is
left out, so the figure is centered as it looks. The dialog states the area the
figure occupies, and the parameters record it under [Export] ("occupied width"
and "occupied height") next to the page size. Where the frame is too small for
the figure even at its smallest (the labels keep their size), the dialog says
so. The resolution of the 3D image is its own, not the one set: the pixels of
the cut image over the width it has on the page ("3D image resolution [dpi]"
under [Export], and in the dialog); the image alone, not the color bar beside
it, which is drawn as vectors in a PDF. The
axis cross is part of the GL scene: three rods along the edges of the bounding
box, drawn before the volume and depth-tested like it, so the sample hides an
axis where it lies in front of it. They are opaque, in the hues of pyqtgraph's axis
item (x blue, y yellow, z green), darker on a light background (at least 4:1
contrast to white), and as thick as the export's line width: on screen at the
screen's resolution, in an export at the export's scale, for which the image is
read back once more. (A GL line would be 1 px wide whatever is asked, and
pyqtgraph's own axis item, yellow at 60 % opacity for y, all but vanishes on
white.) The rods cannot be thinner than one pixel of the framebuffer. Each axis
label stands beyond its axis's end, along the axis, and moves further out while
it would cover the sample (by at most a third of the view); the labels are placed
once the cut is known, and the cut always takes them in. The option "Grid" (both 3D
views, off by default) adds half-transparent gray lines on the three faces of the
bounding box that are at the back from the current camera, chosen anew as the
view turns. They are spaced by the scale bar's length, a round number (1, 2 or
5 x 10^n nm) of about a quarter of the volume's largest extent, so grid and bar
agree when both are shown; they stand at the multiples of that length. Like the
axes they are rods in the scene, drawn before the volume and depth-tested, half
as thick as the axes, and part of the exported image. The color bar is drawn at the width
its labels need, at scale 1, so its text has the export's font size like every
other plot. The scale bar is not taken from the view, where it sits in the
bottom-left corner: the export places it under the sample, left-aligned with
it, half a line below it, with its label above it and a quarter of a line of
the font clear of the bar. The cut takes in bar and label and grows by as much
on the opposite side as they add, so the sample stays where it is without the
bar.

Every axis's ticks point outward, toward their labels, on screen and in an
export (pyqtgraph points them into the plot), so they do not reach
into bars, step curves or maps or cover a color bar's colors. This holds for
all plots, not only bar charts: a tick inside the plot area covers data in a
histogram or a map as much as in a bar chart, and one rule for every figure of
a paper reads more consistently than a mix. The axes are drawn as in MATLAB
(`lime_apt.app._plot_common.style_axis`, applied to every axis where the views
set their theme, so no view draws its own): the axis line lies just outside
the plot area, its inner edge on the area's edge; each tick starts at the line
and points away from the area, with flat ends; where both axes meet, their
lines join in one point with square ends, so the corner is closed and nothing
sticks out beyond either line, at any line width; no tick is drawn at a corner,
where the other axis stands (within a line width of it, major or minor), since
it would only lengthen that axis' line — a label there stays, e.g. the "0" of
a count axis. The multiplicity axes lay no tick below 1: the view shows 0 to
n + 1 so that the bars centered on the integers have room, and pyqtgraph put a
major tick on 0, unlabeled because its text would reach past the axis' end —
a multiplicity that does not exist. pyqtgraph leaves out the label of any major
tick whose text would reach past either end of an axis and kept the tick; that
could leave unlabeled ticks on the axes of the multiplicity,
the field course, the spectrum, the interface proxigram and the PME profile of
the Correlations view. A tick of a level that carries labels is now drawn
only with its label; a level without labels of its own — minor ticks, the steps
between the decades of a logarithmic axis, whose minor level repeats the
decades labeled by the major one — keeps all its ticks. pyqtgraph put the line one unit outside the area (at 1 pt a gap, at
2 pt reaching in), started the ticks at the area's edge with square ends half a
line inside it, and let a tick at the corner stick out beyond the other axis:
a knot instead of a corner. The opposite axes (top, right) are not shown in
any view; a color bar draws its scale on the right, its other three sides are
frame lines without ticks, which join the same way. Qt's PDF writer places the
whole page up to about 0.1 % higher toward the bottom (text and lines alike,
about 0.2 pt at the lower edge of a 80 mm page), which moves lines and plot
area together. Axes of an integer quantity (multiplicity,
pulses since the previous event, also as fields of the Correlations view)
have ticks on integers only, on screen and in the export.

In an export every tick is opaque in the axis color, and its length says
whether it carries a label: a labeled tick is a full one, an unlabeled (minor)
one half as long. pyqtgraph draws each finer tick level fainter and shorter
whether it is labeled or not; on the multiplicity axis every other labeled tick
(1, 3, 5 ...) came out gray and short.

Error bars in an export have flat line ends (a square or round end sticks out
by half the line width beyond the beam), and the beam of an error bar standing
on a bar is at most half as wide as the bar. An error bar shorter than the line
is wide is drawn without beams: at a line width of 2 pt the beams of the small
errors on the multiplicity bars were blots on top of each bar.

<a id="export-recorded"></a>

### What is recorded

Every export records what the plot was made from: LIME version and commit
(`+dirty` with uncommitted changes), the version of the export format (`export
format`, [Stability of the export formats](#export-stability)), date, view and plot; the dataset by name,
size, modification time and ion count, taken when it was loaded (no hash: at
up to 4.4 GB a hash would add a second full read to every load); the range file
by name and SHA-256; the view's settings that determine the plot, including
fixed parameters without a control (e.g. the window, number of mixes and seed
of an event-mixing control); the shown axis ranges and color scale (a count
scale in counts, not in the log10 its bar works in); and the export settings,
with the size the export came out at. A view that computes from a result
records the parameters of that result, not of its controls (the field view).
The parameters are taken while the plot is restyled for the export, so they
describe the exported picture: a colormap that follows the theme is recorded as
the light export shows it, not as the dark screen shows it again afterwards.

The text, `key = value` lines under `[section]` headings, is embedded in the
file — an iTXt chunk "LIME plot parameters" in a PNG, a `<metadata>` element
in an SVG, the document information (Subject) of a PDF — and, with "Write
metadata file" ticked in the export dialog (off at first), also written beside
it as `<name>.txt`. The line `metadata file = on` or `off` under [Export] says
which. A test reads it back from all three formats with readers independent of
the writing code. To read it without the file beside the picture:

- **PNG:** `exiftool figure.png` lists it as "LIME plot parameters"; in Python,
  `PIL.Image.open("figure.png").text["LIME plot parameters"]` (Pillow).
  The chunk is not compressed, so a text editor shows it too, near the start
  of the file.
- **SVG:** open the file in a text editor; the text is the element
  `<metadata id="lime-plot-parameters">` near the top.
- **PDF:** the document properties of a PDF reader, field "Subject" (some
  readers show only its first line there); `exiftool figure.pdf`, or in
  Python `pypdf.PdfReader("figure.pdf").metadata.subject`.
- **CSV** (data and table exports): the `#` comment lines above the header
  ([Exporting the data](#export-data)); they never have a file beside them.

While a view computes, or still shows its previous result next to controls
already set to the next one, its plot is not exported: the parameters would not
describe the picture.

<a id="export-data"></a>

### Exporting the data

Every 2D plot also exports the data it shows: "Export data…" in its right-click
menu and in the menu of its export button. A 3D image has no data export (its
profile and proxigram are 2D plots of their own and have one).

**What.** The data of the plot's visible data items, in full: not only the
zoomed part, whose range is recorded in the metadata. Controls are left out —
handles, hover markers, zoom bands, guide lines, range bands, texts.

- A curve or points: `x`, `y`. A histogram: `x_low`, `x_high`, `y`, the bin
  edges. Values as computed, not the log10 drawn on a logarithmic axis.
- Bars: `x`, `y`; the multiplicity distribution exports the corrected counts at
  their multiplicity (not beside it, as drawn), at their true value where the
  bar is cut off at the top of the chart, negative ones too (drawn as a
  triangle without a bar), and a column `reliable` (`false` where the bar is
  drawn dashed, above "Reliable up to m").
- Error bars go with the curve or bars they stand on: `error` where symmetric,
  else `error minus` and `error plus`, in the unit of y.
- Several series in one plot: one file in long format, a column `series` with
  the legend name (where a plot has no legend, a name the view gives: "observed"
  and "corrected", "all ions" and the ranges of the mass spectrum, the pairs of
  the field course).
- A map: one row per bin, `x_low`, `x_high`, `y_low`, `y_high`, `value`, in data
  units — counts where the color scale is a logarithmic count scale (the image
  holds their log10), V/nm, residuals, and so on; `x_label` and `y_label` where
  an axis names its ticks (species). In a map of counts (Saxey, dead time,
  Correlations) a bin without an event is 0, though the plot shows it
  empty: the sum of the values is then the number of entries in the range (in
  the symmetric Saxey map twice the number of pairs). A bin without a valid
  value — grayed out for too few ions (field map, successor matrix) or with a
  denominator of 0 — is an empty field, not 0. The field map adds the column
  `upper bound [V/nm]`, the bound a hatched bin holds.

**Format.** CSV, UTF-8, comma as separator, point as decimal separator, numbers
at full precision (Python's `repr`: a value read back is the same value),
`true`/`false`, an empty field for no value. Column names carry their unit in brackets
(`x_low [Da]`, `value [ions]`; [Names of columns and keys](#export-names)). Above the header the
metadata of the plot export ([What is recorded](#export-recorded): LIME, the plot with its shown
ranges, dataset, range file, parameters) as comment lines starting with `#`,
with a [Data] section that names the quantities on x, y and value and the
number of comment lines. No file beside it. The save dialog offers a second type, "CSV
for Excel (German locale)": the same file, metadata included (its line `format` says how it is
written), with a semicolon as separator, a decimal comma in the number fields and a UTF-8 byte
order mark,
which Excel set to German needs to read numbers as numbers and umlauts
correctly; the standard CSV stays the default, whatever the system language (the
number fields of the program show the point as well, and the program writes thousands in
texts with a narrow space and in tables not at all, so no comma ever stands for a thousands
separator). `pandas.read_csv(path,
comment="#")` reads the standard one. `numpy.genfromtxt(path, delimiter=",", comments="#")`
reads the numbers; numpy takes the first line of a file as the header even if
it is a comment, so for the names pass `names=True, skip_header=` the number of
comment lines.

<a id="export-names"></a>

### Names of columns and keys

The columns of the data and table exports and the keys of the parameters follow these rules:

- A unit stands in square brackets after the name (`Bin width [Da]`, `y [%]`), never as part of a
  word. A quantity without a unit has no brackets.
- The same quantity has the same name and unit in every tab.
- A count names what is counted: `[ions]`, `[events]`, `[pairs]`, `[pulses]`.
- A value from 0 to 1 has `fraction` in its name (`PME fraction`, `Atom fraction Al`), a value in
  percent has `[%]` (`PME [%]`): 0.67 and 67 cannot be confused.
- No abbreviations except established quantities (PME, PMI, ToF, ROI); symbols of the method
  (`n_max`, `p1`, `q`) stay.
- A parameter key that starts with a capital is the label of a control; one in lowercase names a
  value without a control, such as a fixed parameter or a result.
- PLY comments are plain ASCII (`theta`, `deg`, `->`, `^3`), as the format asks; the CSV files and
  pictures are UTF-8 and keep the characters.

<a id="export-tables"></a>

### Tables and surfaces

Some tables have an export of their own, as a button beside them: the table of measurements and the
fit results of the meta analysis (**Export table…**, **Export fit parameters…**,
[Meta analysis: export](#meta-analysis-export)) and the feature list of the Interface tab's isosurface
mode (**Export table…**, [Interface: export](#interface-export)). The save dialog offers the two kinds
of the data export, CSV and "CSV for Excel (German locale)", written the same way
([Exporting the data](#export-data)): one row per row of the table, one column per value. The
comment lines above the header ("LIME table data") record LIME, a [Table] section with the table's
title and view, the dataset and range file where the view has one, the settings it was made with
under [Parameters], and a [Data] section with the format, the number of rows and the number of
comment lines. A value that does not exist (a fit not determined, a mean without a result) is an
empty field. The other tables are copied with Ctrl+C or the
right-click menu ([Copying tables](#getting-started-copy-tables)).

The Interface tab's **Export surface…** writes the surface of the features as a binary PLY file
(little-endian; `lime_apt.io.ply`), which ParaView, MeshLab, Blender and most other 3D programs read:
an element `vertex` with the float coordinates `x`, `y`, `z` in nm, and an element `face` with a list
of three vertex indices and an int `feature`, the number of the feature the triangle belongs to.
The header's `comment` lines record, in ASCII: a first line with the LIME version; `commit`,
`export format` and `exported` (the time of the export), as under [LIME] of the other exports;
`dataset`, `range file` and `range file SHA-256`; the settings the surface was computed with (mode,
field, target species, voxel size, minimum occupancy, smoothing, threshold, features, margin,
minimum feature size, region) as `key = value`; and the features written. Features without a
single triangle give a message ("There is no surface to export …") and no file. The surface is
the one drawn: a marching-cubes surface of the smoothed field ([Isosurface mode](#interface-isosurface-mode)),
for display and export, not the distance the proxigram is measured with.

A plot that the view does not show at the moment cannot be exported: the 3D volume tab's map only in
its 2D display, its 3D image only in 3D (the message says "The plot is not shown"). A plot that shows
the PME or the PMI, or the detector or a projection, is named after what it is, not after one of its
quantities ("Profile", "2D map", "Field map"); the parameters say what it shows.

<a id="export-stability"></a>

### Stability of the export formats

Scripts that read LIME's exports find a column or a value by its name. From version 1.0 on, these
names are kept stable, and a change to them is announced by a number in the file itself. Version
1.0 writes export format 2.

**Stable from 1.0:**

- the header of the metadata: `key = value` lines under `[section]` headings — embedded in a PNG,
  SVG or PDF and in the metadata file beside it, as `#` comment lines above a CSV's header (`#
  LIME plot data`, `# LIME table data`), as `comment` lines in a PLY;
- the section names ([LIME], [Plot], [Dataset], [Range file], [Parameters], [Export], [Data],
  [Table]) and the keys in them, the keys of [Parameters] included (named after the setting and its
  unit, e.g. `Bin width [Da]`);
- the columns of the data and table exports: their names, with the unit in brackets, and their
  meaning;
- the separators of the two kinds of CSV: comma and decimal point in "CSV", semicolon, decimal
  comma and a byte order mark in "CSV for Excel (German locale)" ([Exporting the data](#export-data));
- the elements and properties of the PLY file ([Tables and surfaces](#export-tables)).

**How a change is versioned.** Every export states the version it follows: `export format = 2`
under [LIME] (in a PLY, `comment export format = 2`). A new key, column or section does not change
the number: a script that reads by name does not notice it. A key, column or section renamed or
removed, or a unit or meaning changed, raises the number by 1, and the change is listed in the
changelog under "Export format". A script can therefore check the number and stop on one it does
not know. The meta analysis session (`.limecompare`) has a version of its own
([Session file](#meta-analysis-session-file)).

**Not stable:** the values themselves (they depend on the data, the settings, the time and the
computer), the order of keys within a section, the text copied with Ctrl+C or **Copy** from a table
or a view (meant to be read, not parsed), the wording of the program's window — labels, tooltips,
messages — and the settings LIME remembers between sessions ([Remembered settings](#getting-started-remembered)),
which a new version may read differently or set back.

<a id="file-formats"></a>

## Appendix D. File formats

<a id="file-formats-epos"></a>

### The .epos file and the multiplicity convention

An `.epos` record is 44 bytes, **big-endian**, and consists of nine
`float32` and two `uint32` fields: reconstruction coordinates x, y, z (nm),
mass-to-charge ratio (Da), time of flight (ns), DC voltage and pulse voltage
(V), detector coordinates (mm), as well as `pslep` (pulses since the last
event) and `ipp` (ions per pulse).

The convention of the two integer fields is decisive: **they are set only for
the first ion of a pulse**; for all following ions of the same event they are
zero. The multiplicity per ion follows from this by expansion:

```python
first = raw["ipp"] > 0
ipp = raw["ipp"][first]
mult = np.repeat(ipp, ipp)
event = np.repeat(np.arange(ipp.size), ipp)
assert mult.size == raw.size
```

The assertion at the end is an effective self-test: it fails if the
endianness, the record size or the field order were assumed wrongly.

<a id="file-formats-rrng"></a>

### Range files

A `.rrng` file is read by its section and key names, not by line position. Empty lines, arbitrary
whitespace, both line-ending conventions (LF and CRLF), a missing line break at the end of the file
and a UTF-8 byte order mark are accepted.

**Overlapping mass ranges.** The species of an ion is found by counting the ranges active at its
mass-to-charge ratio, which is correct for any number of nested overlaps. If all overlapping ranges
belong to the same species, that species is assigned instead of an ambiguity
([Species of an ion](#mass-spectrum-species)).

<a id="file-formats-dithering"></a>

### Detector coordinates

The detector coordinates `det_x`, `det_y` are used as stored. The library can add uniform noise of
±0.025 mm to them when reading (`dither=`, with an explicit seed, off by default; the program does
not). Without it, distributions of detector distances show a comb of discrete spikes instead of a
smooth curve; that is expected, not a defect.

<a id="validation"></a>

## Appendix E. Validation

LIME's numbers are validated against data whose answer is known. The generators of the test suite
([synthetic.py](../tests/synthetic.py), [synthetic_dissociation.py](../tests/synthetic_dissociation.py),
[synthetic_unranged.py](../tests/synthetic_unranged.py), [synthetic_guide.py](../tests/synthetic_guide.py)) write
datasets with a known multiplicity structure, known decays and known spatial structure; the tests
compute what an analysis must give on them by hand or from the generator's parameters and compare.
Where a quantity has no closed answer, a second implementation computes it: the modules of
`lime_apt.reference` do the same computation in plain NumPy, written to be read rather than to be
fast, and the tests compare the two bit for bit or to the last digits. The control groups are
validated by null tests on data without any correlation ([Why random positions](#controls-random-positions)).
The methods behind the multiple-event analysis are described in
[Köttgen et al. 2026](#ref-koettgen-2026).

The checks of each method are described with it:

- [Correction for the detection efficiency](#multiplicity-efficiency-correction) and
  [Errors of the PME, the counts and the corrected PME](#multiplicity-errors)
- [Two correct procedures](#statistics-procedures) and [Local fractions and composition](#statistics-local)
- [The sector estimate](#saxey-sector), [Tracks whose parent is not in the range file](#saxey-parent-outside)
  and [Tracks with an unranged fragment](#saxey-unranged-fragment)
- [Field: validation](#field-validation)
- [Isosurface mode](#interface-isosurface-mode)
- [Meta analysis: validation](#meta-analysis-validation)

Tests that need measured data run only where the data are available locally (`-m slow`).

<a id="validation-legacy"></a>

### Comparison with EPOSA

Results exported from EPOSA, the MATLAB application by Jens Keutgen that LIME is a rebuild of,
were compared with LIME's, computed from the same files with the same parameters, on measured
datasets of different materials (tests on measured data, not published with the program). Every result either agrees exactly or differs only
by a convention of EPOSA, shown by repeating LIME's computation with that convention:

- **Multiplicity distribution.** Identical in every multiplicity, except for one ion: EPOSA
  always leaves out the last ion of a dataset. LIME counts it.
- **Saxey histogram.** Identical bin for bin when the pairs are every pair of every multiple event
  (not doubles only), entered in both orientations, in 0.1 Da bins, and LIME is given the same ions
  EPOSA was given.
- **Distances on the detector** within multiple events and between successive events. EPOSA
  moves every detector coordinate by a random amount of up to ±0.025 mm without a fixed
  seed, so its bins can only be compared within the spread this alone causes. LIME's library, given
  the same displacement ([Detector coordinates](#file-formats-dithering); the program does not use
  it), agrees within the spread between repetitions of its own computation with different seeds.
  EPOSA's distribution between successive events pairs consecutive events of any
  multiplicity at most one pulse apart, from the last ion of the earlier event to the first ion of
  the later one. LIME's curve of successive single events ([Mode 2](#pair-correlation-mode-2)) keeps
  only the pairs of two single events, a part of these pairs; that restriction has no counterpart
  in EPOSA.
- **Co-evaporation.** EPOSA's value is the Pearson residual $(O-E)/\sqrt{E}$ with a
  hypergeometric expectation. LIME's observed counts and multinomial expectations, put into that
  formula, agree with it up to the finite-population correction
  ([Multinomial instead of hypergeometric](#coevaporation-multinomial)), and its
  [standardized residual](#coevaporation-residual) has the same sign in every combination.
  EPOSA's error column is not ported ([Error calculation](#coevaporation-errors)).

The other results were not compared: they have no counterpart in EPOSA, or its result
could not be exported. New in LIME are among others the [significance display](#saxey-significance)
and the [in-flight dissociation](#saxey-dissociation) of the Saxey tab, the
[correction for the detection efficiency](#multiplicity-efficiency-correction) and the
[errors of the PME](#multiplicity-errors), [events split across pulses](#multiplicity-split-events),
the event-mixing control of the [pair correlation](#pair-correlation-method), [Succession](#succession), [Field](#field) and the
[Meta analysis](#meta-analysis). They are validated as described above, on synthetic data with a
known answer and against the reference implementations.

<a id="negative-results"></a>

## Appendix F. Negative results

These findings are recorded because they saved effort and prevent the same
paths from being taken again.

**An excess at one large multiplicity.** When a multiplicity holds more events than the course of
its neighbors predicts, the quick checks are whether its events differ: their mean pair distance and
pair correlation on the detector, their species, their share of unranged ions. If all of these lie
smoothly between the neighboring multiplicities, the events are inconspicuous and there are simply
too many of them: look at the acquisition first ([Events split across pulses](#multiplicity-split-events)) and compare with a
second dataset of another material and instrument before reading the excess as a property of the
specimen.

**Dissociation is not found via detector distances.** The idea that dissociation products land
close together on the detector and can be picked out that way did not hold. A selection by detector
distance also selects by how well the ions are ranged: the time-of-flight correction deteriorates
with the angle of incidence and the peaks broaden toward the detector edge, so pairs far apart are
ranged worse whatever they are. Decay tracks are found in the Saxey histogram ([In-flight dissociation](#saxey-dissociation)).

**The quotient is unsuitable for extended structures.** See [The correlation-normalized histogram](#saxey-normalized). The
route via the significance was necessary, not merely more convenient.

<a id="open-points"></a>

## Appendix G. Open points

- Estimate of the systematic contribution of the range boundaries to PME and
  PMI ([What actually dominates](#statistics-range-boundaries))
- Implementation of the cluster bootstrap or the linearized variance as the
  productive error calculation ([Two correct procedures](#statistics-procedures))
- Analytical track method for dissociation detection ([Dissociation: physics](#saxey-dissociation-physics))
- Telling an acquisition artifact at large multiplicities from a property of the specimen
  with a second dataset of another material and instrument ([Negative results](#negative-results))
- Curved interfaces: the isosurface mode measures across curved surfaces, but the shift of a curved
  surface by the smoothing (about $\sigma^2 H$) is not corrected, near cut edges the distance on the
  grid can be off by up to a voxel, and an exact distance to the triangles is not computed for every
  ion ([Isosurface mode](#interface-isosurface-mode)); there is no other implementation to compare
  with
- Sensitivity of the proxigram to the choice of the iso-concentration
  threshold ([Isosurface without a triangle mesh](#interface-isosurface))
- How and why $\chi^2/n$ changes across the multiplicities
  ([Co-evaporation: reading the result](#coevaporation-reading))

<a id="architecture"></a>

## Appendix H. Architecture

<a id="architecture-why"></a>

### Why a new implementation

LIME replaces the multi-hit part of EPOSA, a MATLAB application written by Jens
Keutgen, whose analysis logic was interwoven with the callbacks of its user
interface, so that a single analysis could not be called from a script or its
result processed further. LIME is a rebuild of EPOSA, not a line-by-line port:
some computations were carried over from its MATLAB code, others were derived
anew. How the results are checked is described in [Validation](#validation).

<a id="architecture-language"></a>

### Language and dependencies

Python was chosen not for speed but for maintainability and succession: the
probability that someone in the group can keep maintaining the software in
five years is considerably higher for Python than for Julia, Rust or C++.

The existing Python package APAV covers part of the functionality and was
consulted as a reference, but not included as a dependency — its last commit
dates from 2023, and an unmaintained dependency in the core merely shifts the
maintenance problem.

<a id="architecture-separation"></a>

### Separation of library and user interface

All analysis functions are pure: they receive arrays and return arrays or
dataclasses. They know neither files nor a user interface, so that every
analysis can be called from a script as well as from the program, and it also keeps
open the question of which user interface is built later (desktop
application, notebook or extension of existing software).

<a id="architecture-license"></a>

### License

GPL-3.0-or-later. The procedures for deconvolving overlapping mass peaks
follow AtomProbeLab by Andrew J. London ([AtomProbeLab](#ref-london-atomprobelab); [London et al. 2017](#ref-london-2017);
[London 2019](#ref-london-2019)), which is itself licensed under GPL
v3 or later.

<a id="architecture-export"></a>

### Plot export: the plot on screen, restyled and set back

The export is not drawn anew from the data. The plot item on screen is
restyled for the export — theme, line widths, fonts, size, the current zoom
held fixed —, rendered, and set back, in one synchronous call without the
event loop running in between (`lime_apt.app._plot_export.render_plot`).
Nothing of the export reaches the screen, and every change is recorded with its
inverse, so the original is the same afterwards even if rendering fails; a
test compares pens, fonts, visibility, geometry and view range of every item
before and after an export, also one that raises. The live preview of the
dialog runs the same code at a lower resolution.

A second implementation that draws each plot again (e.g. with matplotlib) would
have to repeat what every view draws — species colors, range bands, hatching,
markers, legends — and could differ from the screen without anyone noticing.
Restyling the original keeps one drawing code for screen and file.

<a id="architecture-field-threads"></a>

### The field: computing on threads, in one pass

Every map of a pair -- the whole measurement (one bin), the course and the
detector or projection map -- is the same computation with other bins: per
block of whole events (`event_blocks`, cut at an event boundary, so no event
is ever split between blocks) the ions are assigned to the pair's ranges,
put into the bins, and grouped by (bin, event) for the error over events;
the groups are summed per bin in a first pass, and the residuals against
the ratio in a second ([Field: error](#field-error)).

`charge_state_ratios` does this for several binnings at once. Each block is
read and assigned once; each binning makes its bin index and groups from
it. The blocks run on a thread pool (`core.threads`; the number of threads
from the free memory, `FIELD_BYTES_PER_ION` per ion of a block and thread),
and the sums are formed in block order (`event_ratio.ratios_in_blocks`,
the same operations as the loop over the blocks), so every map is bit for
bit what it was computed alone on one thread -- checked on synthetic data
(1, 2 and 8 threads, blocks of 1, 97 and 1000 ions, background, event
selection, bounds). It was also checked on measured data
([script](../studies/performance/20_field_bit_identical.py)). The groups of the first
pass are kept for the second as far as the free memory, less the reserve
and the threads' share, allows; the blocks whose groups were not kept are
gone through again in the second pass, with the same result. The field
worker computes the whole measurement, the course and the map of a pair
with one call (`compute_field_maps`), a later map alone with one more.
Cancelling stops before the next block.

Measured before and after in one session on a large dataset, 8 threads, one pair 1+/2+
([script](../studies/performance/21_field_compare.py)): every computation of the tab (the first one
with the whole measurement, the course and the map; a map or a projection alone) became several
times faster, with several cores busy, at a higher peak of memory.

Before, the first computation went over the ions six times (three maps, two
passes each), each pass on one core; a large part of every pass was the
assignment to the ranges (measured step by step, [script](../studies/performance/19_field_steps.py)). The
higher peak is the threads' blocks and the kept groups; with less free
memory there are fewer threads and fewer kept groups.

The errors over events of the composition (PMI, mean fragment size, the
atom fractions of all elements in one pass), of the PME
(`multiplicity_statistics`) and of the PME-vs-field profile go the same
way (`ratios_in_blocks`), equally bit-identical.

<a id="architecture-memory"></a>

### Memory and run time of the Saxey control

On a large dataset the working memory of the machine filled up. The suspicion
that the control pairs of all ten mixes were in memory at the same time did
not hold: each mix had already been counted into its histogram and discarded
beforehand, and the peak was the same for ten mixes as for one. Per mix,
however, it was very large, about 80 bytes per real pair (measured with
`tracemalloc`, linear in the number of pairs): several
`int64` arrays over all pairs (event, partner, own and foreign ion, indices),
plus the `float64` conversion including the mirroring in the histogram. On a
large dataset that is many gigabytes, renewed for each of the ten mixes.
In addition, event starts and event sizes and the number of events without a
partner were recomputed in every mix, the latter with a sort over all pairs.

Now (`EventMixingControl` in `core/pairs.py`) real and control pairs run
through in blocks of at most `CONTROL_BLOCK` = 4 194 304 pairs; each block is
counted into the histogram immediately and discarded. The event starts and
sizes, the set of real pairs with a partner and the number of events without
a partner depend only on the window and the multiplicities and are computed
once, as `int32`; the partner drawing is done in blocks. The Saxey histogram
counts each order `(m_i, m_j)` once and adds the transpose, instead of
concatenating both orders. The real pairs `(i, j)` still hold 8 bytes per
pair; `event_pairs` now builds them directly as `int32` per distance instead
of via `int64` lists and copies (measured peak 12 instead of 33 bytes per
pair). The result is **bit-identical** to the previous state, with the same
seed: a change of block must not alter the random sequence, which per mix
draws first the partners, then all own, then all foreign ion positions. A mix
therefore runs twice over the blocks, first on a copy of the generator that
only skips past the own positions, then with the original for the own and the
copy for the foreign positions.

Measured with `tracemalloc` (peak of the NumPy allocations of significance
and pair correlation, with ten mixes) and as the peak of the memory occupied
by the process ("committed"): before, the peak grew with the number of pairs;
now the rest of the peak grows with the number of events (event starts, sizes,
partners: 12 bytes per event, plus the working arrays briefly), no longer
with the pairs and not with the mixes, and the run time is shorter as well. Most
of the time is spent in the random draws (`Generator.integers` with array
bounds), which cannot be made shorter for the same random sequence. A test
([test_control_memory.py](../tests/test_control_memory.py)) checks the peak allocation on a synthetic
dataset and the block boundaries.

<a id="glossary"></a>

## Appendix I. Glossary

The terms of this guide and of the program, with what they mean here and the German term. Where a
term is used in only one way on purpose, the row says so ("not …").

**Events and multiplicity**

| Term | Meaning | German |
|---|---|---|
| **event** | The ions one pulse produced, at least one. | Ereignis |
| **multiplicity** | The number of ions of an event; recorded on its first ion ([The .epos file](#file-formats-epos)). | Multiplizität |
| **multiple event** | An event of multiplicity 2 or more; not "multi-hit event" ("multi-hit" is said of the detector only). | Mehrfachereignis |
| **single event** | An event of one ion; not "single-hit event". | Einzelereignis |
| **singles / multiples** | The event selection of a tab: single events only, multiple events only. | Singles / Multiples |
| **hit** | One ion as the detector registered it. | Treffer |
| **single hit** | The hit of a single event. | Einzeltreffer |
| **ions per pulse** (`ipp`) | The field of the `.epos` file that holds the multiplicity, on the first ion of an event. | Ionen pro Puls |
| **pulses since the previous event** (`pslep`) | The field of the `.epos` file that counts the pulses since the last event, on the first ion of an event ([The pslep convention](#pulse-statistics-pslep)). | Pulse seit dem letzten Ereignis |
| **pulse gap** | The number of pulses from one event to the next. | Pulsabstand |
| **evaporation multiplicity** | The number of particles that left the specimen together, not the number of hits recorded. | Verdampfungsmultiplizität |
| **PME** | Probability of multiple events: the share of ions that belong to a multiple event; ion based, not event based. | PME (Anteil der Mehrfachereignisse) |
| **PMI** | Probability of molecular ions: the share of the ranged ions whose species has more than one atom ([PMI](#composition-pmi)). | PMI (Anteil der Molekülionen) |
| **mean fragment size** | The mean number of atoms per ranged ion. | mittlere Fragmentgröße |
| **detection efficiency** (ε) | The share of the ions arriving at the detector that it records; a property of the instrument and of the dataset, never a setting of the program. | Detektionseffizienz |
| **thinning** | The loss of ions by the detection efficiency, which turns a true multiplicity distribution into the observed one (binomial thinning). | Ausdünnung |
| **response matrix** | The probabilities of observing an event of true multiplicity n as one of multiplicity k ([Correction for the detection efficiency](#multiplicity-efficiency-correction)). | Antwortmatrix |
| **detection rate** | The ions recorded per pulse, set by the operator. | Detektionsrate |
| **dead time** | The time after a hit in which the detector cannot record a second one close by; "dead-time" as an adjective (dead-time histogram). | Totzeit |
| **burst** | Events in consecutive pulses, more often than chance, from a local burst of evaporation. | Schub |

**The specimen, the data and the range file**

| Term | Meaning | German |
|---|---|---|
| **dataset** | One measurement as an `.epos` file, with its range file if there is one. | Datensatz |
| **specimen** | The sample that was measured; "tip" only in fixed phrases (tip radius, tip surface). | Spitze, Probe |
| **range file** | The `.rrng` file that assigns mass-to-charge intervals to species ([Range files](#file-formats-rrng)). | Rangefile |
| **range**, **range boundaries** | One interval of the range file, half-open: its lower boundary counts to it, its upper one not ([Species of an ion](#mass-spectrum-species)). | Range, Rangegrenzen |
| **species** | What a range stands for: an atom or a molecule with its charge; ranges of the same composition are one species. | Spezies |
| **ranged** | An ion whose mass-to-charge ratio lies in a range of exactly one species. "Assigned" is used only as a verb. | zugeordnet |
| **unranged** | An ion in no range. | nicht zugeordnet |
| **ambiguous** | An ion in the ranges of several species; it has no species. | mehrdeutig |
| **isotope** | One isotope of an element; the peaks of a species are its isotopic combinations (isotopologues). | Isotop |
| **charge state** | The charge of an ion, 1+, 2+, … | Ladungszustand |
| **charge state ratio (CSR)** | The ratio of the counts of two charge states of an element, higher over lower ([Field](#field)). | Ladungszustandsverhältnis |
| **mass-to-charge ratio** (m/n) | The mass of an ion over its charge number, in Da. | Masse-zu-Ladung |
| **mass spectrum** | The histogram of the mass-to-charge ratio. | Massenspektrum |
| **time of flight** (ToF) | The flight time of an ion from the specimen to the detector, in ns. | Flugzeit |
| **time-of-flight difference** | The difference of the flight times of two ions of an event, the later minus the earlier. | Flugzeitdifferenz |
| **standing voltage**, **pulse voltage** | The DC voltage at the specimen and the voltage of a pulse on top of it. | Stehspannung, Pulsspannung |
| **detector coordinates**, **detector distance** | Where an ion hit the detector (mm), and the distance of two hits there. | Detektorkoordinaten, Detektorabstand |
| **reconstruction coordinates** | The position of an ion in the reconstructed specimen (nm). | Rekonstruktionskoordinaten |
| **background** | Counts between and under the peaks that belong to no peak. | Untergrund |
| **sideband** | A band beside a peak or a track from which its background is estimated. | Seitenband |
| **molecular ion** | An ion of more than one atom. | Molekülion |
| **fragment**, **fragment size** | A charged product of a molecular ion that split; its number of atoms. | Fragment, Fragmentgröße |
| **dissociation** | The splitting of a molecular ion, in flight or at the specimen. | Dissoziation |
| **evaporation**, **co-evaporation** | Field evaporation of atoms from the specimen; of several ions in one event. | Verdampfung, Koevaporation |
| **overlap** | Two ranges, or two peaks, sharing masses. | Überlappung |

**Tabs, maps and displays**

| Term | Meaning | German |
|---|---|---|
| **view** | One tab of a dataset. | Ansicht |
| **user interface** | The program's windows and controls; not to be confused with an interface of the material. | Oberfläche |
| **interface** | A boundary between two regions of the material; the tab is "Interface analysis". | Grenzfläche |
| **isosurface** | The surface where a scalar field equals a threshold. | Isofläche |
| **feature** | A connected region of voxels above or below the threshold, in the isosurface mode ([Isosurface mode](#interface-isosurface-mode)). | Feature |
| **margin to surface** | Voxels this close to the specimen's surface do not count. | Randabstand |
| **cut edge** | Where a feature's surface ends at the edge of the voxels that count. | Schnittrand |
| **signed distance** | The distance of an ion to a surface, positive on one side. | vorzeichenbehafteter Abstand |
| **proxigram** | A quantity binned over the distance to an interface. | Proxigramm |
| **plane fit** | The plane through the points of an isosurface (plane mode). | Ebenenanpassung |
| **smoothing**, **delocalization** | Spreading each ion's contribution over neighboring voxels with a Gaussian, before a field is evaluated. | Glättung, Delokalisierung |
| **voxel** | A cubic cell of the 3D grid. | Voxel |
| **projection** | Every ion summed along a direction of view onto a plane ([Projections](#volume-3d-projections)). | Projektion |
| **top view**, **side view** | The projection along z ("Top (x–y)"), and along a direction at the angle θ about z ("Side"). | Draufsicht, Seitenansicht |
| **pixel** | A square bin of a 2D map of a projection (nm). | Pixel |
| **pooled PME** | Ions of multiple events over all ions of a pixel, both summed; not a mean of PMEs. | gepoolte PME |
| **detector map** | The field map in detector coordinates, not a projection. | Detektorkarte |
| **bin width**, **histogram** | The width of one class of a histogram; the counts per class. | Binbreite, Histogramm |
| **correlation histogram** | A 2D histogram of two quantities per ion; the tab is "Correlations". | Korrelationshistogramm |
| **pair correlation**, **dead-time histogram** | The tabs of the distances of the ions of an event, and of their distance against their time-of-flight difference. | Paarkorrelation, Totzeithistogramm |
| **control pairs**, **event mixing**, **mix** | Pairs of ions from different events that stand for "no correlation"; one pass of drawing them ([Control groups](#controls)). | Kontrollpaare, Event-Mixing, Mischung |
| **null test**, **null sample** | Synthetic data without any correlation; a mix used as if it were the real pairs. | Nulltest, Nullstichprobe |
| **color scale**, **color bar** | How values are turned into colors; the bar beside a map that shows it ([Working with plots](#getting-started-plots)). | Farbskala, Farbleiste |
| **error bars** | The errors drawn around a value. | Fehlerbalken |
| **explanation card** | The text at the top of every tab, with its chevron ([Explanations](#getting-started-explanations)). | Erklärkarte |
| **settings group** | A group of settings that can be opened and closed ([Settings groups](#getting-started-settings-groups)). | Einstellungsgruppe |
| **tooltip** | The text shown when the mouse rests on something. | Tooltip, Hinweistext |
| **plot area** | The area inside the axes of a plot. | Zeichenfläche |
| **bookkeeping**, **cycle** | In the successor matrix: the counts of entering and leaving a class, which balance; an order over three or more classes. | Buchhaltung, Umlauf |

**Decay tracks** (Saxey)

| Term | Meaning | German |
|---|---|---|
| **node**, **self node** | The crossing of the peak lines of two species in the Saxey histogram; of a species with itself. | Knoten, Selbstknoten |
| **peak line** | The stripe of one peak's m/n across the Saxey histogram. | Peaklinie |
| **decay channel** | Parent → fragment + fragment, from the range file ([Channels](#saxey-channels)). | Zerfallskanal |
| **decay track** | The curve on which the two fragments of a channel land, from its node to its parent end. | Zerfallsbahn |
| **parent ion**, **fragment ion** | The molecular ion that splits in flight; one of its two charged products. | Mutterion, Fragmention |
| **parent end** | The end of a decay track on the diagonal, at the parent's m/n. | Mutterende |
| **band**, **side band** | The stripe within 1 FWHM of a decay track; the two stripes beside it subtracted as background. | Band, Seitenband |
| **acceptance** | The share of a decay track left visible beside the peak lines, or the share of it in the sector. | Akzeptanz |
| **sector**, **sector estimate** | The pairs off the peak lines with both ions between the peak lines and one heavier, one lighter than the nearest crossing; their excess turned into decays ([The sector estimate](#saxey-sector)). Not a bound in either direction. | Sektor, Sektor-Schätzung |
| **take-back** | The part of a decay's sector pairs the event-mixing control subtracts again. | Rücknahme |
| **mirror test** | A candidate's excess on its track against the excess on the track mirrored across the straight line between its ends; a hint, not a criterion. | Spiegeltest |
| **structure**, **suggested formula** | A line of the pair map with significantly more pairs than the control (stage B); a channel that explains it, of which there can be several. Never "assigned" or "identified". | Struktur, Formelvorschlag |
| **apparent parent m/n** | Where a line ends on the diagonal; a property of the line. | scheinbares Parent-m/n |
| **saturation** | How close a multiplicity class is to the largest sector excess any number of decays in it gives. | Sättigung |

**Statistics**

| Term | Meaning | German |
|---|---|---|
| **error**, **standard error** | The standard deviation of an estimate; in this guide always statistical unless the text says otherwise. | Fehler, Standardfehler |
| **uncertainty** | What is not known of a value, statistical and systematic. | Unsicherheit |
| **spread** | The spread across datasets or repetitions. | Streuung |
| **design effect** (DEFF), **cluster sample**, **intraclass correlation** | How much a sample of correlated units (the ions of an event) is worth less than independent ones ([Errors over events](#statistics)). | Designeffekt, Clusterstichprobe, Intraclass-Korrelation |
| **ratio estimator**, **linearized variance** | A ratio of two sums over events; the variance of it by the delta method. | Verhältnisschätzer, linearisierte Varianz |
| **bootstrap**, **cluster bootstrap**, **repetition** | Resampling with replacement; of whole events; one pass of it. | Bootstrap, Cluster-Bootstrap, Wiederholung |
| **Pearson residual**, **standardized residual** | (O − E)/√E, and the same divided by √(1 − p) ([Co-evaporation](#coevaporation-residual)). | Pearson-Residuum, standardisiertes Residuum |
| **null hypothesis**, **expectation** | What would be seen without the effect; the expected value under it. | Nullhypothese, Erwartung |
| **excess**, **deficit** | Observed above or below the expectation. | Überschuss, Defizit |
| **bound** | An upper or a lower limit. | Schranke |
| **counting statistics** | The scatter of counts (Poisson, multinomial). | Zählstatistik |
| **percentage points** | The difference of two percentages. | Prozentpunkte |
| **order statistic** | A value sorted by size, such as the lighter of two ions. | Ordnungsstatistik |
| **bit-identical** | The same numbers to the last bit. | bitgleich |

<a id="errors"></a>

## Appendix J. Error messages

Every message LIME shows when something did not work, with its cause and what to do. Text in
angle brackets stands for what the message fills in. LIME opens no dialog for a failed computation:
a tab shows a red banner where its result would be, and the status bar shows the same line for
10 s. Warnings that need no action (a remembered setting that no longer applies, a range file
whose [Ions] section does not match its ranges) go into the log only ([Log file](#getting-started-log)).

**At the start**

| Message | Cause | What to do |
|---|---|---|
| Dialog "LIME could not start": Windows blocked one of LIME's program files while LIME was starting, so LIME has to close. The block comes from an Application Control policy such as Smart App Control, not from LIME or from your data. Such a block is often temporary: starting LIME again usually works. (Then the blocked module, the file and where the log file is.) | Smart App Control or another application control policy of Windows refused to load one of LIME's program files. | Start LIME again. If the block stays, see [Installation](#getting-started-installation). |
| Status bar: LIME closed unexpectedly last time; see crash-last.log (Help → Open log folder). With the last step: "LIME closed unexpectedly last time (last step: <step>); see crash-last.log …"; the tooltip of the status bar lists the last 30 steps. | The previous run ended without closing: a crash, for example in a graphics driver or on a read error of a file on a network drive, or the process was killed. | Nothing for this run. If it recurs, save **Help → Save diagnostic report…** and attach it to a bug report ([Reporting a problem](#getting-started-log)). |
| In a 3D view, instead of the image: The 3D view needs OpenGL, which is not available here (e.g. Remote Desktop or a virtual machine). All other views work. | No usable OpenGL (version 2 or newer) on this computer or in this session. | Use LIME on the computer itself rather than over Remote Desktop, or on a computer with a graphics driver; the other tabs work as usual. |

**Loading a dataset** (in the status bar, after "Failed to load dataset: ")

| Message | Cause | What to do |
|---|---|---|
| This .epos file contains no records. | The file is empty. | Export the reconstruction again. |
| The size of this file (<n> bytes) is not a multiple of the 44-byte record size of an .epos file. The file is cut off or damaged, or is not an .epos file. | A copy that broke off, a damaged file, or another format (e.g. `.pos`, which LIME does not read). | Copy or export the file again; check that it is an `.epos` file. |
| No multi-hit information in this file. The ions-per-pulse field of this .epos file is empty, … | The reconstruction was exported without the multiplicity of the events (and without the pulses since the last event, if the message says so). | Export the reconstruction again with multi-hit information included. |
| Inconsistent or truncated .epos file. The ions-per-pulse values announce <n> ions, but the file holds <m> records. … | The multiplicities of the events do not add up to the number of ions: the file is cut off, damaged, or was filtered after the export ([The .epos file](#file-formats-epos)). | Export the reconstruction again, unfiltered. |
| no ranges found in <path> | The range file holds no range LIME can read ([Range files](#file-formats-rrng)). | Choose the right range file, or check it in the program that wrote it. |
| A message of Windows, e.g. "[Errno 2] No such file or directory" or "[Errno 13] Permission denied" | The file was moved, deleted or is locked, or the network drive is not reachable. | Check the path and the drive; copy the file to a local drive ([Loading data](#getting-started-loading)). |

**Recent files** (in the status bar)

| Message | Cause | What to do |
|---|---|---|
| Still checking whether <name> is reachable -- try again in a moment. | LIME is still checking in the background whether the file exists, which on a slow network drive takes a while. | Choose the entry again in a moment. |
| <name> was not found (missing or unreachable). | The file was moved or deleted, or its drive is not connected. | Connect the drive, or open the file from its new place; **Remove missing entries** clears such entries. |

**In a tab** (red banner, and in the status bar)

| Message | Cause | What to do |
|---|---|---|
| Failed to compute <what>: <reason>, e.g. "Failed to compute multiplicity statistics: …", "Failed to compute Saxey correlation: …", "Failed to compute the decay channels: …" | The computation of the tab stopped with an error; the reason is the program's own text, and the log holds the details. The tab then shows no result -- not the one before, which belonged to other settings -- and has nothing to export. | Check the settings the reason names; otherwise save a diagnostic report and report it. |
| Cannot correct multiplicity distribution: <reason> | The efficiency correction cannot be computed for these settings: "efficiency must be in (0, 1]" or "efficiency_err must be >= 0". | Check **ε** and the correction's other settings ([Settings](#multiplicity-settings)). |

**Exporting**

| Message | Cause | What to do |
|---|---|---|
| Dialog "Export data": <reason> Export once it is done, where <reason> is "The plot is being computed.", "The plot still shows the previous result while the new one is computed." or "The plot is not shown." | The plot does not show the result of the settings shown yet, so its parameters would not describe it. | Wait until the computation is done, or show the tab, then export again. |
| The last computation failed; there is no result for this dataset to export. (dialog "Export data", a table's export, "Export surface", or in the export dialog) | The tab's computation failed (red banner, see **In a tab** above); the tab shows no result, and nothing older is exported in its place. | Change the settings the banner's reason names until a result is shown, then export again. |
| The plot shows no result of this dataset. (same places) | The tab has no result of its own dataset on display: nothing has been computed for this part of the tab yet (e.g. "Decay channels" before **Compute**). | Compute the result, then export again. |
| The preview failed: <reason> / The export failed: <reason> (in the export dialog) | The picture could not be made or written, e.g. no write permission in the folder or a full drive. | Choose another folder or file name. |
| The data could not be exported: <reason> / The table could not be exported: <reason> | The CSV file could not be written, e.g. it is open in Excel or the folder is not writable. | Close the file in the other program, or choose another file. |
| There are no features yet. / There is no surface yet. / No feature is selected. (Interface) | The isosurface mode found no feature at this threshold, has not computed yet, or no feature is ticked. | Change the threshold, wait for the result, or tick a feature. |
| There is no surface to export: the features have no triangles (the threshold is not crossed between two voxels that count). (Interface) | Every voxel that counts of the features chosen lies on one side of the threshold, so the surface has no triangle and there is nothing to write. | Change the threshold, or choose other features. |
| The surface could not be exported: <reason> (Interface) | The PLY file could not be written. | Choose another folder or file name. |

**Meta analysis** (red banner on the page)

| Message | Cause | What to do |
|---|---|---|
| Not a number: '<text>' is not a number; <field> of <measurement> is left as it was. | A value typed into a numeric field of the table is not a number. | Type a number, with a decimal point. |
| The session could not be saved: <reason> | The session file could not be written: no permission, or the folder is gone. | Choose another folder. |
| The session could not be opened: <file> is not a LIME meta analysis session … | The file is not a `.limecompare` file of LIME (the message adds "not a ZIP archive" or "no session.json" where that is why). | Open a `.limecompare` file written by LIME. |
| The session could not be opened: <file> is damaged or incomplete and cannot be opened (<detail>). | Part of the file is missing or altered, e.g. an incomplete copy. | Copy the file again from where it came, or add the measurements again. |
| The session could not be opened: <file> was written by a newer LIME … / has an unknown session version … | The file needs a newer LIME, or its version entry is damaged. | Update LIME; otherwise add the measurements again. |
| The session could not be opened: <file> was written by a development version of LIME before the session format was fixed … | A file of the study scripts of the development ([Session file](#meta-analysis-session-file)). | Add the measurements again. |
| Status "failed" in a row (the reason in the tooltip of the status) | Reading or extracting that measurement failed, e.g. its file is not found or cannot be read (the reasons of [Loading a dataset](#errors) above). | Fix the file or the range file of the row and compute again; the other rows are not affected. |

**Help menu**

| Message | Cause | What to do |
|---|---|---|
| Could not open the user guide; the log file says why (Help → Open log folder). | The guide's page is missing from the installation, or no web browser could be started. | Read the log; install LIME again if the page is missing. |
| Dialog "Save diagnostic report": The report could not be saved: <reason> | The ZIP file could not be written. | Choose another folder. |

<a id="appendix-screenshots"></a>

## Appendix K. About the screenshots

Every picture in this guide is taken of the program itself, running on a synthetic dataset; no
measurement enters a picture. The dataset ([synthetic_guide.py](../tests/synthetic_guide.py)) is built from the generators
of the test suite: peaks of Al⁺, Co⁺, Nb⁺ and CoNb²⁺ on a flat background, 6000 decays CoNb²⁺ → Co⁺ +
Nb⁺ on their track, the coordinates of a tip, and a multiplicity distribution that looks like a
measured one: true event sizes 1 + Poisson(0.9), binomially thinned with a detection efficiency of
0.80. Its numbers are fixed by a seed. Because the true distribution is known, the corrected
counts in [Correction for the detection efficiency](#multiplicity-efficiency-correction) can be
compared with it.

The pictures of the Dead time tab are taken of a variant of the same dataset with a detector dead
time: the hits of an event land around a common point of the detector (4 mm apart in each
direction, as a standard deviation), the ions of an event are in the order of their time of flight,
and a hit is lost when it arrives less than 4 ns after a hit the detector registered at the same
place, a time that falls linearly to 0 for hits 8 mm apart. The lost hits are taken out of their
events, so the multiplicity distribution of this variant is no longer the one drawn. The pictures
of the Pair correlation tab use this variant too: its hits of an event land close together, which is
what $g(r)$ shows. The other pictures use the dataset without it.

The picture of the Succession tab is taken of a second variant: of the pairs of consecutive single
events whose ion is Al, three in ten get a Co ion as the second ion (the m/n and time of flight of a
Co ion of the dataset), in the very next pulse and about 1 mm from the Al ion on the detector (a
standard deviation of 1 mm in each direction). Nothing else changes; Al after Co stays at chance.

The tabs Field, Interface and 3D volume need what this dataset does not have, structure in space and
two charge states of one element. Their pictures are taken of a dataset of its own (also in
[synthetic_guide.py](../tests/synthetic_guide.py)): a block of 60 × 60 × 90 nm with about six ions
per nm³ of Al and Co, a flat boundary at z = 40 nm with 45 % Co and a local PME of 0.2 below it and
15 % Co and a PME of 0.3 above it, two spheres of 11 and 8 nm radius with a PME of 0.6, and Al²⁺
besides Al⁺, its share falling from 25 % in the middle of the detector to 5 % at its rim and rising by
10 % from the top of the block to its bottom. The events of one or two ions are placed so that the
ion density is the same everywhere, and are written from the top down. The picture of the meta
analysis uses five measurements of a series made the same way, with fewer ions, in which the share
of Al²⁺ falls by 15 % and the PME by 8 % from one measurement to the next; the laser pulse energies
in the table are entered by hand.

The script [guide_screenshots.py](../packaging/guide_screenshots.py) starts the main window with an empty, temporary settings
folder (every tab at its defaults), loads the dataset through the program's own loader, brings each
tab into the state a picture shows and renders it at a fixed size (a window of 1100 × 700 points,
twice that in pixels, taller for the Field tab and the meta analysis), whatever the screen. The window is laid out but not put on the screen, so
the mouse pointer cannot highlight anything. The 3D views are rendered the same way: their OpenGL
image is drawn from its framebuffer, also of a window that is not on the screen (on a computer with
a graphics card; checked against the same window on the screen). Two runs give identical pictures.

    uv run python packaging/guide_screenshots.py   # all pictures into docs/user_guide/img/

<a id="appendix-citations"></a>

## Appendix L. References

<a id="ref-agresti-2013"></a>Agresti, A. (2013). *Categorical Data Analysis*, 3rd ed. Wiley.

<a id="ref-bourke-1994"></a>Bourke, P. (1994). Polygonising a scalar field. [https://paulbourke.net/geometry/polygonise/](https://paulbourke.net/geometry/polygonise/) (accessed 2026-12).

<a id="ref-cochran-1977"></a>Cochran, W. G. (1977). *Sampling Techniques*, 3rd ed. Wiley.

<a id="ref-davison-1997"></a>Davison, A. C., Hinkley, D. V. (1997). *Bootstrap Methods and their Application*. Cambridge University Press. [doi:10.1017/CBO9780511802843](https://doi.org/10.1017/CBO9780511802843)

<a id="ref-haberman-1973"></a>Haberman, S. J. (1973). The analysis of residuals in cross-classified tables. *Biometrics* 29, 205–220. [doi:10.2307/2529686](https://doi.org/10.2307/2529686)

<a id="ref-hellman-2000"></a>Hellman, O. C., Vandenbroucke, J. A., Rüsing, J., Isheim, D., Seidman, D. N. (2000). Analysis of three-dimensional atom-probe data by the proximity histogram. *Microscopy and Microanalysis* 6, 437–444. [doi:10.1007/s100050010051](https://doi.org/10.1007/s100050010051)

<a id="ref-kingham-1982"></a>Kingham, D. R. (1982). The post-ionization of field evaporated ions: A theoretical explanation of multiple charge states. *Surface Science* 116(2), 273–301. [doi:10.1016/0039-6028(82)90434-4](https://doi.org/10.1016/0039-6028(82)90434-4)

<a id="ref-kish-1965"></a>Kish, L. (1965). *Survey Sampling*. Wiley, New York.

<a id="ref-kopylov-1974"></a>Kopylov, G. I. (1974). Like particle correlations as a tool to study the multiple production mechanism. *Physics Letters B* 50(4), 472–474. [doi:10.1016/0370-2693(74)90263-9](https://doi.org/10.1016/0370-2693(74)90263-9)

<a id="ref-koettgen-2026"></a>Köttgen, J., von den Driesch, N., Pawlis, A., Wuttig, M. (2026). Understanding and Designing Phase Change Materials: Insights From Atom Probe Tomography. *Advanced Science*, first published 30 September 2026. [doi:10.1002/advs.202600082](https://doi.org/10.1002/advs.202600082)

<a id="ref-kuensch-1989"></a>Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics* 17(3), 1217–1241. [doi:10.1214/aos/1176347265](https://doi.org/10.1214/aos/1176347265)

<a id="ref-li-1983"></a>Li, T.-P., Ma, Y.-Q. (1983). Analysis methods for results in gamma-ray astronomy. *The Astrophysical Journal* 272, 317–324. [doi:10.1086/161295](https://doi.org/10.1086/161295)

<a id="ref-london-atomprobelab"></a>London, A. J. *AtomProbeLab* (software, GPL-3.0-or-later). [https://sourceforge.net/projects/atomprobelab/](https://sourceforge.net/projects/atomprobelab/) (accessed 2026-12).

<a id="ref-london-2019"></a>London, A. J. (2019). Quantifying Uncertainty from Mass-Peak Overlaps in Atom Probe Microscopy. *Microscopy and Microanalysis* 25(2), 378–388. [doi:10.1017/S1431927618016276](https://doi.org/10.1017/S1431927618016276)

<a id="ref-london-2017"></a>London, A. J., Haley, D., Moody, M. P. (2017). Single-Ion Deconvolution of Mass Peak Overlaps for Atom Probe Microscopy. *Microscopy and Microanalysis* 23(2), 300–306. [doi:10.1017/S1431927616012782](https://doi.org/10.1017/S1431927616012782)

<a id="ref-lorensen-1987"></a>Lorensen, W. E., Cline, H. E. (1987). Marching cubes: A high resolution 3D surface construction algorithm. *SIGGRAPH Computer Graphics* 21(4), 163–169. [doi:10.1145/37402.37422](https://doi.org/10.1145/37402.37422)

<a id="ref-meisenkothen-2015"></a>Meisenkothen, F., Steel, E. B., Prosa, T. J., Henry, K. T., Kolli, R. P. (2015). Effects of detector dead-time on quantitative analyses involving boron and multi-hit detection events in atom probe tomography. *Ultramicroscopy* 159, 101–111. [doi:10.1016/j.ultramic.2015.07.009](https://doi.org/10.1016/j.ultramic.2015.07.009)

<a id="ref-okabe-2008"></a>Okabe, M., Ito, K. (2008). Color Universal Design (CUD): How to make figures and presentations that are friendly to colorblind people. [https://jfly.uni-koeln.de/color/](https://jfly.uni-koeln.de/color/) (accessed 2026-12).

<a id="ref-peng-2018"></a>Peng, Z., Vurpillot, F., Choi, P.-P., Li, Y., Raabe, D., Gault, B. (2018). On the detection of multiple events in atom probe tomography. *Ultramicroscopy* 189, 54–60. [doi:10.1016/j.ultramic.2018.03.018](https://doi.org/10.1016/j.ultramic.2018.03.018)

<a id="ref-saxey-2011"></a>Saxey, D. W. (2011). Correlated ion analysis and the interpretation of atom probe mass spectra. *Ultramicroscopy* 111, 473–479. [doi:10.1016/j.ultramic.2010.11.021](https://doi.org/10.1016/j.ultramic.2010.11.021)

<a id="ref-schiester-2025"></a>Schiester, M., Hans, M., Primetzhofer, D., Köttgen, J., Czettl, C., Schalk, N., Tkadletz, M. (2025). Out-of-sync co-evaporation in atom probe tomography: Shifting perspectives on compositional biases in TiC and TiN coatings. *Surface and Coatings Technology* 518, 132879. [doi:10.1016/j.surfcoat.2025.132879](https://doi.org/10.1016/j.surfcoat.2025.132879)

<a id="ref-sharma-2005"></a>Sharma, G., Wu, W., Dalal, E. N. (2005). The CIEDE2000 color-difference formula: Implementation notes, supplementary test data, and mathematical observations. *Color Research & Application* 30(1), 21–30. [doi:10.1002/col.20070](https://doi.org/10.1002/col.20070)

<a id="ref-tegg-2024"></a>Tegg, L., Stephenson, L. T., Cairney, J. M. (2024). Estimation of the Electric Field in Atom Probe Tomography Experiments Using Charge State Ratios. *Microscopy and Microanalysis* 30(3), 466–475. [doi:10.1093/mam/ozae047](https://doi.org/10.1093/mam/ozae047), [https://academic.oup.com/mam/article/30/3/466/7688643](https://academic.oup.com/mam/article/30/3/466/7688643); preprint arXiv:2402.04608.

<a id="ref-wong-2011"></a>Wong, B. (2011). Points of view: Color blindness. *Nature Methods* 8, 441. [doi:10.1038/nmeth.1618](https://doi.org/10.1038/nmeth.1618)
