# Changelog

All notable changes to this project are documented in this file.
Issue numbers up to version 1.0 refer to the private development repository.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **DOI (Refs #146).** LIME's releases are archived on Zenodo. The README has the DOI badge, and
  "Citing LIME" and `CITATION.cff` (`identifiers`) give the DOI of all versions, 10.5281/zenodo.25579114.

## [1.0.0] - 2026-12-23

The first public release of LIME.

### Added

- **3D volume: histogram of the voxel values (Closes #152).** A collapsible section "PME histogram"
  ("PMI histogram" for the PMI) below the plots, closed at first, counts the valid voxels of the
  volume -- those that meet the minimum occupancy -- by their value: *x* the PME or PMI from 0 to 1,
  *y* the number of voxels, in bins of an adjustable width (default 0.01). It shows at a glance
  whether the specimen is uniform (one narrow peak), has regions of different behavior (several
  peaks) or a tail of high values. The values are those of the 3D view, from the same result, so
  nothing is counted over the ions again and the volume itself is unchanged; the line under the plot
  gives the number of valid voxels, the mean and the median. Whether it is open and the bin width are
  remembered like the other settings of the tab. It is empty in the 2D display. It exports as PNG,
  SVG or PDF, and its data as CSV (left and right edge of each bin and the number of voxels); the
  export format stays 2, since only a new export is added. The user guide's chapter 3D volume
  describes it.
- **User guide: comparison with the program LIME replaces (Refs #146).** Appendix E names which
  results were compared with the older MATLAB application on measured data (multiplicity
  distribution, Saxey histogram, detector distances within multiple events and between successive
  events, co-evaporation), the convention of the older program behind every deviation, and which
  analyses are new in LIME and how they are validated instead.

### Fixed

- **3D volume: the PMI could be shown for the previous species selection, in versions 0.22.0 to
  0.24.0 (Closes #156).** If a species was deselected or selected again in the species list while
  the 3D volume tab computed the PMI with "All ions", the computation running was taken for the one
  asked for and finished with the previous selection: volume, profile and histogram belonged to it
  but were shown, and could be exported, as current. A PMI volume, profile or 2D map exported with
  0.22.0 to 0.24.0 after the species selection was changed during its computation should be computed
  again. The tab now tells computations apart by what their counts depend on -- for the PMI always
  the species assignment --, so such a change restarts the computation with the new selection. The
  PME of all ions, which does not depend on the species selection, is still not recomputed when it
  changes. Results are otherwise unchanged.
- **3D volume and Interface: "Fix range to 0–1" switched during a computation applies to its result
  (Closes #157).** If the check box was switched while the 3D volume (3D or 2D map) or the Interface
  tab (plane or isosurface mode) was computing, the result that arrived kept the color range of the
  previous state while the check box showed the new one. Only the colors and the color bar were
  affected, also in exported pictures; values and data exports were correct. The color range of an
  arriving result now follows the check box as it is, set the same way as switching the check box
  sets it. Switching it still starts no computation.
- **The depth axis label is whole and centered (Refs #146).** "Depth below the top of the
  reconstruction (nm)" was cut off at the right of the 3D volume tab's profile beside the 2D map, and
  in small windows also in the profile beside the 3D view and in the Field tab's course. The label now
  stays in the middle of its axis, inside the plot, and takes two lines where the plot is narrower
  than the text; the same applies to the Correlations tab's PME profile and to exports of a very small
  width. The text of the label, and every exported value, are unchanged.
- **Interface, isosurface mode: the proxigram is no longer squeezed by the feature table (Refs
  #146).** The table took a fixed share of the height, at the start size leaving the proxigram about
  70 px, its y-axis numbers on top of each other. The table is now as high as its rows need, its rows
  closer together, and the proxigram has the rest: about 200 px at the start size, the table
  scrolling below two rows. In a lower window both give way. On a short y axis fewer numbers are
  written. The window's smallest size is unchanged.
- **Interface: a hint in the proxigram's title no longer pushes the plot out of its panel (Refs
  #146).** A long hint ("No plane fitted yet — see the plane fit summary below." and the others) was
  one line, and the plot grew as wide as it: title and x-axis label were cut off at the right. The
  title and the distance axis label are now wrapped to the plot's width. A panel only a few lines
  high, as at the window's smallest size, still cannot show them whole.
- **File dialogs show files with upper-case extensions on Linux (Closes #150).** The open dialogs for
  .epos files, range files and meta analysis sessions filtered case-sensitively on Linux, so files
  named `.EPOS` or `.RRNG` (as CAMECA software often writes them) were not listed. Their filters now
  name the extension in lower case, upper case and capitalised (`*.epos *.EPOS *.Epos`), and every
  open dialog also offers "All files (*)" for any other spelling. Saving keeps the lower-case
  default extension. Windows behaviour and all results are unchanged.
- **Every control of the top row is whole at the window's minimum size (Refs #153).** In Multiplicity,
  Succession, Interface and 3D volume the lines of the control row below the first were cut off or
  missing when the window was at its minimum size, and in Field, with the settings groups open, the
  last line of a group: the minimum height counted one line of a row that wraps and one line of the
  Field view's note. It now counts the lines the row and the note take at the width they have, so
  the window cannot be made lower than that. Results are unchanged.
- **Succession with very few single events (Refs #153).** When no pair of classes had the 200
  successive pairs a cell needs (a dataset with one or two single events, for example), the tab
  raised "Cannot set range [nan, nan]" and logged it. It now shows the matrix with every cell empty
  and a short hint saying so, with the number of single events in the dataset.
- **Legends of small exports (Refs #153).** A legend inside a plot kept its corner at every export
  size: in Detector distances ("Multiples vs. successive singles") it covered the histograms already at
  the default 120 x 90 mm, and below about 90 mm wide it reached past the plot area and was cut off,
  also in the Multiplicity tab's "Events split across pulses". An export now moves such a legend to a
  corner where it lies whole inside the plot area and covers no data, if need be with its text at
  85 % or 70 % of the font size (at least 6 pt); where no corner is free, the export dialog says so.
  The screen is unchanged, and so are the legends of Multiplicity and Meta analysis, which have their
  own rules.

### Changed

- **User guide: what the diagnostic report contains (Refs #153).** "Reporting a problem" lists the
  contents of the ZIP file "Help → Save diagnostic report…" saves: versions, system, screens and the
  last steps in `system.txt`, the log files and crash logs, which contain local file paths (the log
  folder's, with the Windows user name; those of files that failed; under Linux the source of a
  network drive), and that it holds no data, range files or results. It can be checked before
  sending.
- **No more "pre-release" wording (Closes #153).** The About dialog, `THIRD_PARTY_LICENSES.txt`,
  the notice installed beside `LICENSE`, README and SECURITY.md no longer call LIME a preview or
  pre-release for testing; they say that feedback is welcome and where it goes, which stays true
  with every version. The notice is now called `NOTICE.txt`.
- **Internal: a stale local build is named as such (Refs #153).** `packaging/check_dist.py` and its
  test of a local `dist\LIME` say "dist is stale", with the newest changed source files and the
  remedy `packaging\build.ps1 -SelfTest`, when the folder fails the check and files it is built from
  changed after its `LIME.exe` was written; the test then skips instead of failing on a deviation
  that did not say why (the version resource of the old version, for example).
- **Stricter check of the ions-per-pulse values of an .epos file (Closes #147).** Besides adding up
  to the number of records, every value must now agree with the number of records of its pulse that
  follow it with the value 0. A file whose values add up but do not describe whole pulses -- one
  that was damaged or edited -- was read before, with the ions grouped into the wrong events, and is
  now refused with a message that names the first record where a pulse should start. Files that
  were read before and are consistent read exactly as before.
- **Internal: the computation of the 3D PME volume is a module of its own, free of the GUI (Closes
  #147).** `lime_apt.analysis.pme3d` (`compute_pme3d` with `Pme3dParams` and `Pme3dResult`, and
  converters that give the per-ion multiplicity from first-ion counts or from pulse numbers) can be
  called from Python without Qt and runs on Python 3.10. The 3D volume tab computes through it; its
  results, the export and every setting are unchanged. Importing the module and calling it loads no SciPy (it is
  imported where the efficiency correction and the smoothing of the interface views need it), and the
  Windows memory queries of the thread count set their `ctypes` prototypes on handles of their own, not
  on the process-wide `ctypes.windll.kernel32` and `psapi` (Refs #147).

## [0.24.0] - 2026-12-19

### Added

- **`CITATION.cff` (Refs #146).** How to cite LIME: authors with ORCID and affiliation, license,
  repository and version (GitHub shows it as "Cite this repository").
- **`CONTRIBUTING.md`, `SECURITY.md` and issue templates (Refs #146).** How to set up, check, test
  and commit a change; security problems are reported privately through GitHub; templates for a bug
  report (version, system, steps, and a diagnostic report checked before it is attached) and a
  feature request.
- **Interface: the proxigram shows the local PME, ions and elements at once (Closes #148).** The
  "Proxigram quantity" (Local PME or the target species' concentration) becomes "Proxigram
  quantities", a menu of check boxes: the local PME, any ranged ions (their concentration among the
  ranged ions, independently of the target species) and any elements (their atomic composition, the
  ions decomposed into their atoms as in the Composition tab, with its error over events). The local
  PME is drawn in an upper plot, ions and elements in at.% in a lower one with a legend, both on the
  same distance axis and each shown only when one of its quantities is chosen; every curve has its
  error bars and follows "Minimum ions per bin". In the plane and isosurface modes and along the
  cylinder ROI. The data export of several quantities has a pair of columns per quantity; that of
  one quantity, and its values, are as before. A remembered "Concentration" becomes the ion of the
  target species, "Local PME" the local PME. The target species now belongs to a concentration field
  only. "One curve per feature" needs a single quantity. The proxigram no longer reaches past the
  right edge of its panel once a hint in its title ("No plane fitted yet …") is gone (it stayed cut
  off there until the panel was resized). Results of one quantity are unchanged.

- **README: status, support, test data and citation (Refs #146).** New sections say that LIME is a
  pre-release, where to ask and report (GitHub issues, with the version and, checked first, a
  diagnostic report), how to cite it (`CITATION.cff`, and the article for the methods), and that the
  tests need no measured data (own datasets through `APT_TEST_DATA`, for local tests only).
- **About dialog: larger logo with attribution (CC BY 4.0) (Closes #144).**
  The logo is shown larger, with "Logo: Elias Hildebrand, CC BY 4.0" below it ("CC BY 4.0"
  links to the license), and the dialog says that the logo is licensed separately from the GPL code.
  Results are unchanged.
- **User guide: no links to issues or to files that are not published (Refs #145).** The guide no
  longer links to issues of the development repository or to stored results of measured data; where a
  check on measured data is named, it says that this test is not published with the program.
- **License notes: EPOSA's license and the preview notice (Refs #145).** README, About dialog,
  `THIRD_PARTY_LICENSES.txt` and `PREVIEW_NOTICE.txt` say in one sentence that LIME is a rebuild of
  EPOSA (Jens Keutgen), which takes code from AtomProbeLab (Andrew J. London) and is therefore under
  the GPL-3.0-or-later as well. A preview version is described as a pre-release for which feedback is
  welcome; it no longer asks testers not to pass it on.
- **License notes: the lime icon is credited like the logo (Refs #145).** `THIRD_PARTY_LICENSES.txt`
  names the lime of the loading indicator, cut out from the logo by Elias Hildebrand, with the logo's
  license (CC BY 4.0), marked "adapted" because it is cut out.

### Fixed

- **Interface and Saxey: the feature table and the decay channels need no horizontal scroll bar
  (Closes #149).** The side panel of the Interface tab and the "Decay channels" section of the Saxey
  tab now open as wide as their table's columns need, also with other fonts and styles (as on Linux),
  for every sort order and both headers of the last column; the 3D image or the Saxey plot gets the
  rest (the Saxey plot down to its minimum width). Where the columns fit, the split is as before. A
  divider you moved stays where you put it and is remembered; a split the program sized itself is
  not saved, so the next start sizes it again. Results are unchanged.

### Export format

- **Export format 2 (Refs #148).** Format 2 replaces format 1 (0.23.1); `export format = 2` under
  [LIME] says which one a file has. The data columns keep their meaning and unit. Changed (a script
  reading these must be adapted):
  - `y range` of a proxigram's ion or element concentration is the range the plot shows, in at.%; it
    was a fraction (the concentration columns stay fractions).
  - The values of `Proxigram quantity` under [Parameters] and of `y` under [Data] name the ion, e.g.
    `FeO concentration`; they were `Concentration` and `concentration`.

  New (nothing that exists is renamed or removed by it): the data export of a proxigram of several
  quantities has a column per quantity and one for its error (`PME fraction`, `<ion> concentration
  fraction`, `<element> atomic fraction`, each with `… error`), and the metadata of a picture with two
  stacked plots has `y range 2` and `y-axis log 2` under [Plot]. Every other export is as in format 1,
  apart from `export format = 2`.

## [0.23.1] - 2026-12-16

### Fixed

- **Saxey, Correlations, Dead time and Succession: the controls at the top respond again (Closes #143).**
  In 0.23.0 an invisible, empty area lay over the left part of the control rows of these tabs and took
  the clicks: Mode, color scale, decay tracks, "Decay channels" and "Reset to defaults" in the Saxey
  tab, Mode, x-axis, bins and the color fields in the Correlations tab, and the controls there in Dead
  time and Succession did nothing. It was the place of the color field that the current scale does
  not show. Results are unchanged.

## [0.23.0] - 2026-12-15

### Added

- **Interface: a profile along a cylinder you place (Closes #127).** "Profile: Cylinder ROI (manual)"
  replaces the proxigram by a profile along the axis of a cylinder in the 3D image: the same quantity,
  bins, errors and export, over the position along the axis (0 at the cylinder's center, positive along
  the axis). The group "Cylinder ROI" sets the center, radius, length and direction (θ, φ), with "Axis
  along z", "Axis along view" and "Axis along plane normal" (the fitted plane's normal; Refs #135).
  In the 3D image a click selects the cylinder, a drag moves it parallel
  to the screen, Ctrl + drag tilts it; the profile is computed on release. Dashed lines in the profile
  and rings in the 3D image mark where the axis crosses the isosurface ("Show interface markers"), and
  the export records the cylinder and the crossings. The cylinder is remembered; the proxigram stays the
  default and is unchanged.
- **Species selection: "Select all" and "Remove all" (Closes #133).** Two buttons above the list tick or
  untick every species of the dataset at once; the tabs follow with one update.
- **Linux: a log of the mouse in the 3D views (Refs #129).** With the environment variable
  `LIME_DEBUG_INPUT=1` the Interface and 3D volume tabs log every mouse, wheel and context menu event
  (type, buttons, modifiers, input device) and what LIME made of it (rotate, pan, menu held back or
  sent, the camera after each release). Without the variable nothing is logged.
- **LIME.exe has a version resource (Refs #131).** The file properties in Windows show the company,
  product name, description, version and copyright line.
- **Export: legend on or off (Refs #130).** The export dialog has a check box "Legend", remembered and
  recorded in the parameters, for every plot that has a legend.
- **Every export states its format version (Refs #139).** Pictures (PNG, SVG, PDF, metadata file),
  data and table exports (both kinds of CSV) record `export format = 1` under [LIME], the PLY
  surface as a comment line. The column names, section names and keys of every export are frozen by a test; the user
  guide (appendix C, "Stability of the export formats") says what stays stable from 1.0 and when the
  number goes up.
- **The PLY surface and the meta analysis session record more of where they come from (Refs #139).**
  The PLY header adds the commit, the export format, the time of the export and the range file with
  its SHA-256, as the other exports have them; its earlier lines are unchanged. A saved session
  records the commit beside the LIME version (`lime_commit`); sessions without it still open, and the
  session version stays 3. When LIME fails to start before its window library is loaded, the log's
  first line of that run names the version and commit.

### Changed

- **Labels follow the export names (Refs #142).** For example "Minimum ions per bin" (was "Min
  ions/bin"), "Maximum distance", "Maximum ToF difference", "Logarithmic color scale", "Minimum single
  events", "Window" and "Maximum pulse gap N" with their unit in the field, "x-axis" and "y-axis", and
  axis titles that name what is counted ("count (ions)", "count (events)", "count (pairs)").
  Remembered settings are unchanged.
- **Panels line up (Closes #134).** One set of margins, gaps, padding and corner radii for every panel
  of the main window and its tabs. In the left column "Meta analysis", the dataset list, "Species
  selection", its buttons and its list now share the same left and right edges, and the column starts
  and ends with the tab area. "Meta analysis" is as high as the tile of the current tab and level with
  it, the dataset list level with the frame of the tab page, with even gaps between the four. "Select
  all" and "Remove all" are equally wide: one below the other as wide as the list, or side by side
  with half of it each where the column is wide enough. The window keeps a small margin to its edges,
  panels are 6 px apart everywhere (the settings groups were 4 px apart, "Meta analysis" 2 px above
  the dataset list), and the explanation cards, the open settings groups, the value tiles and the
  notices have the same padding. Every area has the same corners: the tiles, explanation cards,
  settings group headers, banners and notices, and the frame of the tab page (under Windows 11 square
  at the top before) take the corners of the lists beside them, rounded under Windows 11 and square
  under Fusion. The left column can be made narrower than before. Exported figures are unchanged.
- **Export: no text file beside an exported picture unless asked for (Closes #138).** The export
  dialog's check box "Write parameters file" is now "Write metadata file" and is off by default, so an
  export no longer puts a `.txt` beside every picture. The metadata stay in the picture file itself,
  unchanged (PNG text chunk, SVG `<metadata>`, PDF document information); [Export] records
  `metadata file = on` or `off`. Ticked, the `.txt` is written as before and the choice is remembered.
  A choice stored by an earlier version is not taken over, since every export used to store the old
  default. Data and table exports (CSV) never had a file beside them and are unchanged. The user
  guide says how to read the embedded metadata.

### Export format

- **Export format 1 (Refs #139, #142).** The first published version of the export format is 1 with
  the names below. Compared with the formats of 0.22.0 it has two new keys (`export format` under
  [LIME], `metadata file` under [Export]) and renamed columns and keys; the values are the same.
  Later changes that rename or remove a column, key or section, or change a unit or meaning, are
  listed here with a new number. Columns and keys follow common rules now: a unit in square brackets,
  one name per quantity, counts that say what is counted, `fraction` for values from 0 to 1
  (user guide, "Names of columns and keys").

#### Renamed export columns and keys

For scripts written for 0.22.0. "Key" is a key of [Parameters] unless noted, "column" a column of a
data or table export.

| Tab | Kind | 0.22.0 | Now |
|---|---|---|---|
| all plots | key in [Plot] | `x axis log`, `y axis log` | `x-axis log`, `y-axis log` |
| Co-evaporation | key | `min expected` | `minimum expected [events]` |
| Correlations | key | `x axis`, `y axis` | `x-axis`, `y-axis` |
| Correlations | key | `x bins`, `y bins` | `Bins, x-axis`, `Bins, y-axis` |
| Correlations | key | `bins` | `binning` |
| Correlations | key | `x edges`, `y edges` | `x-axis edges [<unit>]`, `y-axis edges [<unit>]` |
| Correlations | key | `x bins used`, `y bins used` | `x-axis bins used`, `y-axis bins used` |
| Correlations | key | `Min ions/bin` | `Minimum ions per bin` |
| Correlations | key | `PME` | `PME fraction` |
| Correlations | column (map) | `value [counts]` | `value [ions]` |
| Correlations | column (profile) | `y` | `PME fraction` |
| Dead time | key | `Max ToF diff [ns]`, `Log color scale` | `Maximum ToF difference [ns]`, `Logarithmic color scale` |
| Dead time, Saxey | column (map of counts) | `value [counts]` | `value [pairs]` |
| Field | column (course) | `upper bound` (true/false) | `is upper bound` |
| Field | column (spectra) | `y` | `y [ions]` |
| Interface | key | `Minimum occupancy` | `Minimum occupancy [ions]` |
| Interface | key | `Max distance [nm]`, `Min ions/bin` | `Maximum distance [nm]`, `Minimum ions per bin` |
| Interface | column (proxigram) | `y` | `local PME fraction`, `<species> concentration fraction` |
| Interface | column (feature table) | `local PME inside`, `concentration inside` | `local PME fraction inside`, `<species> concentration fraction inside` |
| Mass spectrum | key | `x axis` | `x-axis` |
| Mass spectrum | column | `y` | `y [ions]` |
| Meta analysis | column (plot) | `x`, `y`, `x error`, `y error`, `error` | each with its unit, e.g. `x [V/nm]`, `y error [%]` |
| Meta analysis | column (table) | `label`, `date`, `specimen`, `instrument`, `note`, `epos`, `rrng`, `status` | `Label`, `Date`, `Material / specimen`, `Instrument`, `Notes`, `EPOS file`, `Range file`, `Status` |
| Meta analysis | column (table) | `laser_energy_pJ`, `pulse_rate_kHz`, `base_temperature_K`, `pixel_size_nm` | `Laser energy [pJ]`, `Pulse rate [kHz]`, `Base temperature [K]`, `Pixel size [nm]` |
| Meta analysis | column (table) | `detection_rate_percent`, `efficiency`, `efficiency_err` | `Detection rate [%]`, `Detection efficiency`, `Detection efficiency error` |
| Meta analysis | column (table) | `pme_percent`, `pme_err_percent`, `pmi_percent`, `pmi_err_percent` | `PME [%]`, `PME error [%]`, `PMI [%]`, `PMI error [%]` |
| Meta analysis | column (table) | `n_ions`, `n_events`, `n_ranged`, `n_unranged`, `n_ambiguous` | `Ions`, `Events`, `Ranged ions`, `Unranged ions`, `Ambiguous ions` |
| Meta analysis | column (table) | `mean_fragment_size`, `mean_fragment_size_err` | `Mean fragment size [atoms/ion]`, `Mean fragment size error [atoms/ion]` |
| Meta analysis | column (table) | `composition_<El>`, `composition_<El>_err` | `Atom fraction <El>`, `Atom fraction <El> error` |
| Meta analysis | column (table) | `<pair> field`, `<pair> field_err`, `<pair> field_err_poisson` | `<pair> field [V/nm]`, `<pair> field error [V/nm]`, `<pair> field error, Poisson [V/nm]` |
| Meta analysis | column (table) | `<pair> csr`, `<pair> csr_err`, `<pair> csr_err_poisson` | `<pair> charge state ratio`, `… error`, `… error, Poisson` |
| Meta analysis | column (table) | `<pair> n_high`, `<pair> n_low`, `<pair> error` | `<pair> higher-charge ions`, `<pair> lower-charge ions`, `<pair> failure` |
| Meta analysis | column (fits) | `data`, `series`, `fit`, `n`, `weighted`, `through_points`, `note` | `Data`, `Series`, `Fit`, `Points`, `Weighted`, `Through points`, `Note` |
| Meta analysis | column (fits) | `p0_err [..]` to `p3_err [..]` | `p0 error [..]` to `p3 error [..]` |
| Meta analysis | column (fits) | `r2`, `r2_adjusted`, `reduced_chi2`, `curvature` | `R2`, `Adjusted R2`, `Reduced chi2`, `Curvature` |
| Meta analysis | column (fits) | `x_center`, `slope_center`, `slope_center_err`, `curvature_center`, `curvature_center_err` | `Center x`, `Slope at center`, `Slope at center error`, `Curvature at center`, `Curvature at center error` (units unchanged) |
| Multiplicity | column (distribution) | `y`, `error` | `y [ions]`, `error [ions]` |
| Multiplicity | key (split events) | `mixes`, `seed`, `n blocks` | `control mixes`, `control seed`, `blocks` |
| Multiplicity | key (split events) | `histogram range ns`, `bin width ns` | `histogram range [ns]`, `bin width [ns]` |
| Pair correlation | key | `Window (multiple events)`, `Max. pulse gap N` | `Window [multiple events]`, `Maximum pulse gap N [pulses]` |
| Pair correlation | key (successive singles) | `y-axis from`, `y-axis to` | `y-axis from [1/mm]`, `y-axis to [1/mm]` |
| 3D volume | key | `Minimum occupancy` | `Minimum occupancy [ions]` |
| 3D volume | key | `PME per pixel`, `PMI per pixel` | `PME fraction per pixel`, `PMI fraction per pixel` |
| 3D volume | column (map, profile) | `value`, `y` | `PME fraction` or `PMI fraction` |
| Pulse statistics | column | `x_low`, `x_high`, `y` | `x_low [pulses]`, `x_high [pulses]`, `y [events]` |
| Saxey | column (significance map) | `value` | `value [sigma]` |
| Saxey | column (decay channels) | `track error`, `band`, `node`, `parent end` and their errors | the same with `[pairs]` |
| Succession | key | `Min. single events`, `window`, `block`, `partner window` | `Minimum single events`, `window [events]`, `block [events]`, `partner window [events]` |

- PLY surface: the header's comment lines are plain ASCII (`theta`, `phi`, `deg`, `epsilon`, `->`,
  `-`, `^3`), as the PLY format asks. CSV files and pictures keep the characters.

### Fixed

- **Meta analysis: the fit export names the series (Refs #142).** The column `series` of "Export fit
  parameters…" was written empty; it now holds the pair of the fit (column `Series`).
- **Interface: no empty surface file (Refs #139).** "Export surface…" for features without a single
  triangle (every voxel that counts on one side of the threshold) wrote a PLY with no faces and no word;
  it now says "There is no surface to export …" and writes no file.
- **A failed computation leaves nothing older to show or export (Closes #137).** When a computation
  failed, the tab showed the error banner but kept the result before it on display -- that of other
  settings --, and "Export plot…", "Export data…" and a table's export wrote it with the parameters of
  the settings that failed. The tab now removes its result: the banner stays, the plot and its tables
  are empty, Copy gives no rows, and an export says "The last computation failed; there is no result
  for this dataset to export." Each export also checks that the result on display was computed on the
  tab's own dataset, and refuses it otherwise ("The plot shows no result of this dataset."). A tab
  given another dataset removes the previous one's result at once, and the Interface tab computes the
  cylinder's interface markers only from a field of its own dataset. Results are unchanged.
- **Rows of controls: no double gap beside a hidden control (Refs #134).** A hidden control (for
  example a settings group that does not apply in the current mode) still took a gap in its row, so
  its neighbours stood 12 px apart instead of 6.
- **Linux: LIME follows a dark desktop (Refs #129).** LIME stayed light on a dark desktop. It now asks
  the desktop portal for the color scheme (`QT_QPA_PLATFORMTHEME=xdgdesktopportal`) when the variable is
  unset or names a theme PySide6 does not have (the COSMIC session of Pop!_OS sets `qt5ct`); a theme
  PySide6 has, such as `gtk3`, stays. Windows and macOS are unchanged. The log names the platform theme.
- **Linux: the 3D views draw under XWayland (Refs #129).** Started with `QT_QPA_PLATFORM=xcb` in a
  Wayland session, the 3D views stayed empty: PyOpenGL looked for an EGL context where Qt had made a GLX
  one. LIME now tells PyOpenGL which one Qt uses, unless `PYOPENGL_PLATFORM` is set.
- **Linux: no false "Memory is short" warning (Refs #129).** Linux overcommits memory, so its commit
  limit binds nothing, and the "commit left" in the log was negative, with a warning at every
  computation. The log now gives the available memory (`MemAvailable`) there and warns when it falls
  below 1 GiB; the commit is given only with strict overcommit (`vm.overcommit_memory = 2`).
- **Linux: a second LIME no longer takes the first one's crash log (Refs #129).** Each LIME now holds
  a lock on its crash log; a second one writes `crash-<process id>.log` and leaves the first one's alone,
  as on Windows.
- **Buttons keep their size under other styles (Refs #131).** The gray buttons of the light scheme are
  set only under the Windows 11 style; under another one (Fusion on Linux) they were 1–2 px larger.
- **Meta analysis: the legend covers no data at any size (Closes #130).** In small or square exports the
  legend inside could cover points or be cut off at the plot's edge, and outside it could squeeze the
  plot to a strip. A legend that does not fit inside now goes outside, below the plot where beside it
  would leave too little width; where it does not fit there either, it is cut off at the bottom and the
  export dialog says so.
- **Meta analysis: a session file that cannot be read gives a message (Refs #132).** A damaged or
  incomplete `.limecompare` file, or one with a missing entry, raised an error without a message. It
  is now refused with the file's name and the reason, and the page keeps what it showed. A file of the
  development before the session format was fixed is named as such.
- **Multiplicity: the legend stays inside the plot at small sizes (Closes #132).** At 90 × 90 mm the
  legend was wider than the plot area and cut off on the left. Its long entries are now wrapped where
  needed, and a legend with many entries is set tighter so that it covers no bar. The export dialog
  says so where a frame is too small even for that.

### Documentation

- **User guide: a list of references (Closes #141).** Every place marked "citation needed" now cites its
  source by author and year, linked to Appendix L, "References"; sources the guide already named are
  listed there too. The co-evaporation residual is called *standardized residual* instead of adjusted
  residual, since the species fractions are estimated from the same data.

## [0.22.0] - 2026-12-02

### Added

- **Meta analysis: several measurements of a series compared in one place (Closes #114, Closes #125, #126).** A new
  entry "Meta analysis" above the dataset list opens a page that loads its own .epos files, one after
  the other, keeps only what it extracts from each and drops the dataset again. Per measurement: its
  range file (per row, or "Range file for all"), metadata entered by hand (label, date proposed from
  the file, laser pulse energy, pulse rate, base temperature, detection rate, material/specimen,
  instrument, detection efficiency, notes), and the mean values the dataset tabs show, each with its
  error over events -- PME, PMI, mean fragment size, atom fractions of the decomposed composition, and
  the field of every charge state pair of the range file (#125; isotopes as the Field tab proposes
  them per range file, or chosen per pair; an overlap warning as in the Field tab) -- plus field, PME,
  PMI and atom fractions per pixel of the top view or of a side view at an angle θ about z ("View",
  the projection of the Field and 3D volume tabs), at a common pixel size (default 5 nm): the pixels
  those tabs show for the same view, pixel size and minimum occupancy. The pairs shown are chosen under "Pairs", several at once, without
  computing again; another isotope choice computes only that pair again. Each pair shown is a series
  of its own with its own marker shape, outline color, fits and legend entry ("CSR Sb²⁺/Sb⁺"; the
  isotopes of each pair in the Pairs column and the exported plot's parameters), as in the earlier
  evaluation script; the fill stays the laser energy (or the
  measurement's color). The field of all pairs is computed in one pass, each bit for bit as the
  Field tab computes it. A plot of any two quantities or metadata against each other -- among them
  "Atom fraction (decomposed)" of the element chosen under "Element", mean and local, in at.%: the
  Composition tab's atom fractions, every molecular ion split into its atoms --, with error
  bars (optionally with caps of a fixed size, #128), the local values of each measurement as a point
  cloud in its color (with several pairs optionally in the color of the pair's series, #128), colors by a numeric
  quantity with a color bar, the laser energy by default (the color scales of the other tabs and
  "managua"; reversible; measurements without a value gray, a color per measurement if none has
  one), or by measurement (fixed order, a marker shape as second cue), and linear, quadratic and
  cubic fits to the means and optionally to the pooled local points, unweighted (default) or
  weighted (errors scaled by χ²/dof), solved in the centered x (so x close together far from 0 still
  give the least-squares curve); a fit that is not determined (too few points, or x at too few
  different values) shows its reason in the fit table instead of numbers. PME and PMI are shown, fitted and exported in %. The plot takes
  the style of an earlier evaluation script: axes "Field [V/nm]", "PME [%]", PME and PMI from 0 to
  a margin above the highest point or error bar (also after "View All" and in an export), linear
  fits dashed, quadratic dotted, cubic finely dotted, the material as title when all
  measurements share it, and a compact legend that explains only the marker types, in neutral gray
  (outlined marker: mean value; transparent marker: local value; line: polynomial fit; with several
  pairs the marker shape of each charge state ratio): the measurements are told apart by the color
  bar and named in the legend only without one. "Legend: inside" (default) puts it into a corner
  without a point -- the y axis grows at the top if no corner is free --, "outside" beside the plot,
  on screen and in an export alike.
  After every computation and for other quantities on the axes it shows all points again. A table
  beside the plot gives for every fit the measure q of that script with the sign of the curvature,
  (R²quadratic / R²linear − 1)·sign(p2), the curvature, the slope and curvature at the center of the
  data (at the mean x of the fitted points, with errors), R², adjusted R², χ²/dof and the parameters
  with their units and errors -- q and the curvature first, so that they show without scrolling in a
  window 1400 px wide; a fit through its points shows no R² and no q. "PME, efficiency corrected" corrects each
  measurement with its own efficiency.
  Computing runs in the background with progress and cancel; a failure stays with its row. The
  session (measurements, metadata, results with the field of every pair, plot choices; no dataset) is
  saved and opened as a `.limecompare` file, with the files found again through their relative paths when the folder is
  moved; the table (with the field of each pair shown, columns named after the pair), the plot with its
  data and the fit parameters (per series) are exported as elsewhere. The
  means and local values are identical to the bit with those of the dataset tabs and their map
  exports. Method: user guide, chapter 15.
- **User guide, opened from the program (Refs #118).** **Help → User guide** opens a user guide in
  the web browser; it needs no internet connection (one HTML page shipped with the program, formulas
  drawn by the browser). **F1** opens the chapter of the tab in view (of the meta analysis page while
  it is shown), and the explanation card of every tab ends with a link "User guide: <chapter>" in the
  brand green that opens its chapter; the card of "Events split across pulses" links to its section.
  The guide has one chapter per tab and one for the meta analysis, each with the same parts (what it
  shows, how to use it, settings, reading the result, method details, export), a chapter "Getting
  started" and appendices (errors over events, control groups, export, file formats, validation,
  architecture, a glossary with the German terms, every error message with its cause and what to
  do, references still to be added). It takes over the whole method content of `docs/methods.md`, ordered by tab; every
  chapter is written: Getting started (installation, the self-test, loading, the main window, plots,
  export, settings groups, tooltips, About), every tab, and the meta analysis (Field, Interface, 3D
  volume and Meta analysis with every setting, the reading of every table and plot, and every
  export, the feature table and the PLY surface included). The contents column of the page lists the
  chapters; each tab's chapter starts with links to its six parts. Its pictures are taken of the
  program on synthetic datasets, the 3D views included (a dataset with a boundary, two spheres and
  two charge states of Al for the tabs Field, Interface and 3D volume, a series of five for the meta
  analysis). A test it names is a link into the public repository, a study
  only when it is published with the program (others are named without a link); the sentence that
  names a study says what was checked and how, not what it found on real datasets, and
  the guide gives no results of measurements on real datasets. A method named without its source
  is marked "[citation needed: …]" and listed in the last appendix. The source is `docs/user_guide.md`,
  readable on its own; `docs/methods.md` now only says where each of its sections went. In chapter
  12 (Field), "How to use it" is a short list of steps as in the other chapters; the description of
  every part of the tab is under "Method details" (#128).
- **Mass spectrum: the spectrum over the time of flight (Closes #123).** The new selection "x-axis:
  m/n (Da) | ToF (ns)" (remembered, m/n by default) shows the same ions over the raw time of flight of
  the .epos file, in ns (the unit of the file's column).
  The ToF view has a bin width of its own (default 0.5 ns, remembered separately from the one in Da),
  the logarithmic y-axis and the zoom work as before, and the data and image export work on both axes
  and name the axis. The ranges are ranges of m/n: the colored areas and the range table are left out
  of the ToF view, with a note. The m/n spectrum is bit-identical to before.
- **3D volume: PMI, the probability of molecular ions, as a second quantity (Closes #122).** The
  "3D PME" tab is now called "3D volume". The new selection "Quantity: PME | PMI" (remembered, PME
  by default) lets the voxels show the PMI instead of the local PME: of the ranged ions in a voxel,
  the fraction whose species is molecular (more than one atom). It is the Composition tab's PMI
  restricted to the ions of the voxel, computed with the same two ion sets, so the voxels add up
  exactly to that tab's numerator and denominator for the whole tip (unranged and ambiguous ions are
  in neither). Grid, minimum occupancy, smoothing, 3D and 2D display, profile, color bar and export
  work as for the PME; the exported plot names the quantity. The minimum occupancy counts the ranged
  ions of a voxel and "Ions" does not apply to the PMI. Without a range file "Quantity" is grayed
  out (with a tooltip saying why) and the PME is shown. The PME is bit-identical to before, and the
  settings remembered for the former 3D PME tab stay valid.
- **Interface view: arrows show the proxigram's positive side in the 3D image.** In the isosurface
  mode a few small arrows stand on the surface of each selected feature and point inside; in the plane
  mode one arrow runs from the plane's centroid along its normal towards the higher field. The new
  checkbox "Show direction" (Display group, on by default, remembered) switches them; the exported 3D
  image shows them as the screen does. The proxigram's axis already named the positive side
  ("positive inside", "+: higher field") (Closes #117).
- **Pulse statistics: zoom and an adjustable bin width.** The histogram zooms like the mass spectrum
  (rectangle zoom, zoom along an axis, Ctrl + wheel, right-button pan, "Reset zoom" or a double-click).
  The bin width of "pulses since previous event" can be set in the view ("Bin width", remembered;
  "auto" is the width the histogram had before: one pulse per bin, or as many as keep it within 500
  bins). A chosen width is never narrower than that one. The histogram at the default width is
  bit-identical to before (Closes #120).
- **Co-evaporation: sort the table by a click on a column header.** A click sorts by that quantity
  (numbers as numbers, not as text; empty cells last), a second click reverses the order; the sorted
  column's header carries ▲/▼ like the isosurface feature table's. The table still starts in the
  order of descending |residual|, and keeps a chosen order when it is filled again. Nothing exported
  depends on the table's order (it has no export of its own; the matrix export is built from the
  result) (Closes #119).
- **Copy tables as text (Refs #118).** Every table of the program (composition, co-evaporation,
  decay channels and their candidates and structures, mass spectrum ranges, multiplicity counts,
  split events, field, interface features, meta analysis) copies its selected cells with **Ctrl+C**
  or **Copy** in its right-click menu, and all of them with **Copy whole table**: the column headers
  as the first line, the cells separated by tabs, as shown (decimal point, no thousands
  separators), ready to paste into Excel or Origin. **Copy for Excel (German)** copies the same
  with a decimal comma in the numbers, as "CSV for Excel (German locale)" writes them. Before,
  Ctrl+C copied the current cell alone.
- **crash.log: a stack for the next crash without a traceback (Refs crash report).** LIME now has
  Python's `faulthandler` write the stacks of all threads to `crash.log` in the log folder when it
  dies in native code (a driver, a library, a file on a network drive that cannot be read); a
  normal exit deletes the file. At the next start a file left there is kept as `crash-last.log`,
  copied into the log, and the status bar says "LIME closed unexpectedly last time; see
  crash-last.log", with the last step of that run; its tooltip shows the last 30 steps (see the
  next entry), which `crash.log` keeps for that.
- **The log tells what happened in a session (Refs crash report).** So that a crash can be
  explained without asking the user, every session starts with LIME's version and commit (with
  "uncommitted changes: yes/no" for a git checkout), the versions of Python, Qt, PySide6, pyqtgraph,
  NumPy, SciPy and PyOpenGL, the system, the logical processors, RAM, the commit limit and the page
  file, and the screens with their scaling; the OpenGL driver follows once a 3D view checks it. Then
  one line per step: a dataset loaded or removed (ions, events, bytes mapped from the file and held
  in memory, whether it lies on a network drive, how many datasets are loaded then), a dataset or tab
  shown, the meta analysis, a dialog, an export, an OpenGL context created or destroyed, and every
  computation started and ended, with its view, its settings, its duration and whether it finished,
  failed, was canceled or was stopped with its dataset. The memory (working set and private commit
  of LIME, free RAM, commit left, result caches) is logged on every load, before and after every
  computation and every 30 s when it changed; a warning when the commit left falls below the
  threads' memory reserve of 4 GiB. Qt's own messages, Python's warnings (e.g. a RuntimeWarning of
  numpy; the Windows program has no console to show them), exceptions in background threads and
  exceptions in `__del__` now go into the log too.
- **Help → Save diagnostic report… (Refs crash report).** Saves a ZIP file for a bug report: the
  log files, the crash logs, and the versions, system, memory and last steps of the session. No data
  files and no range files (the log names the files loaded).

### Changed

- **Meta analysis: q has the sign of the curvature (Refs #128).** q = (R²quadratic / R²linear −
  1)·sign(p2), p2 the quadratic coefficient of the quadratic fit. The original evaluation script, and
  the development versions of LIME before this release, took sign(p1), the slope of the parabola at
  x = 0: a point mostly far outside the data, so the sign depended on where x = 0 lies and could turn
  over with a shift of every x. Only the sign can differ, the size of q is the same. q is not saved
  in a session file; an older session shows the new sign when it is opened.
- **Color bars: the scale follows the limits.** After a change of the limits (a marker released, a
  value typed, "auto", a click on the bar) the bar's scale runs exactly from the lower to the upper
  limit, in every view with a color bar, the markers sitting near its ends (about 4 % and 96 %), as
  they did with "Fix range 0-1". It used to follow the data range and changed only when a marker
  fell below half of it, so a bar could be half yellow or half blue. While a marker is dragged the
  scale stays fixed; to widen the range beyond the bar, release and drag again, click on the bar or
  type the value. Log-count scales follow the rule in log10 units (Closes #121).
- **Interface, isosurface mode: "Show PME volume" is on by default.** The field's volume is drawn behind
  the surfaces by default, as in the plane mode (0.21.0: off); it can veil the surfaces, and switching it off in
  Display shows them more clearly (Refs #109). A value remembered before stays valid.
- **3D volume: "Fix range to 0–1" is chosen per quantity, and the PMI starts automatic (Refs #122).**
  The PME stays fixed to 0–1 as before; the PMI, which usually lies near 1, starts with the range of
  its own data, where 0–1 shows little contrast. The box shows the choice of the quantity shown, and
  each is remembered on its own ("Reset to defaults" sets both back). What was remembered for the PME
  stays valid.
- **Collapsed settings groups (Field, Interface, 3D volume): only an effective deviation is highlighted.**
  A group header is highlighted (bold, colored, framed) only if one of its settings differs from the
  default *and acts in the present state*. A changed setting that does nothing right now (the Field
  view's θ outside the side view, the sideband widths with the background off, a smoothing σ with the
  smoothing off, the 3D volume view's 2D settings in the 3D display) stays in the summary, but in a
  muted color that reads in both color schemes and in a contrast theme, and turns highlighted when
  the state where it acts is chosen. The Interface view's grid group no longer lists the other mode's
  sigma at all. The header tooltip says what highlighted means (Closes #116).
- **Mass spectrum: the same labels on the logarithmic y-axis at every range (Refs #123).** Between
  the powers of ten the ticks stay but carry no number. Before, the numbers 2 to 9 of each decade
  were written as well whenever the counts spanned fewer than about four decades, as in the
  time-of-flight spectrum (where the topmost one also stood cut off at the edge), while the m/n
  spectrum showed powers of ten only. Both x-axes use the same axis now.
- **Pulse statistics and pair correlation g(r): numbers at the powers of ten only on a logarithmic
  axis (Refs #128)**, like the mass spectrum: the ticks between the decades stay, without a number.
  Before, the numbers 2 to 9 of each decade were written as well whenever the plot spanned fewer than
  about four decades.
- **Mass spectrum, ToF view: the explanation says the time of flight is raw (Refs #123).** The text
  now states that it is not corrected for the voltage or the flight path, and that the peaks are
  therefore wider than in the m/n spectrum, because the voltage changes during the measurement.
- **3D views: dragging with the right mouse button pans the image (Refs #124).** In Interface and
  3D volume a left drag rotates and the wheel zooms, as before; a drag with the right button now
  moves the image, like the middle button, which still does. A right click without moving the mouse
  still opens the context menu where there is one, a right drag opens none. The explanations of
  both tabs say "Drag to rotate, right-drag to pan, scroll to zoom".
- **The plots follow the light or dark mode of Windows (Refs #128).** LIME starts with light plots in
  light mode and dark ones in dark mode, and switches them with the mode while it runs. Before, the
  plots were dark at every start. **View → Light plot background** stays and overrides the mode until
  it changes the next time.
- **Light mode: the buttons in the gray of the frames around them (Refs #128).** In the light mode of
  Windows the push buttons were almost white, lighter than the explanation cards and the headers of
  the settings groups beside them; they now have the same gray and border, a lighter gray under the
  mouse, a darker one while pressed, the window's gray when disabled. Their size is unchanged, and the
  input fields stay white. Dark mode and contrast themes are unchanged.
- **US spelling in the program's texts (Refs #128):** "Color by", "Color scale", "color", "gray",
  "centered", "neighboring", "millimeter" instead of "Colour", "grey", "centred", ... (the meta
  analysis page, its exported plot parameters, tooltips and explanations). The remembered settings
  keep their keys: values stored before are read as before.
- **Texts of the program name the user guide, not internal files (Refs #118).** The tooltip of the
  detection efficiency (Multiplicity) and the explanation of Pulse statistics pointed to a file of
  the source code; they name the user guide's section now, and four tooltips no longer name
  functions of the code.
- **The explanation cards point to the user guide instead of `docs/methods.md` (Refs #118).** The
  last line of a tab's explanation card reads "Computed in: …; reference: …" without the section
  numbers of `docs/methods.md`, followed by the link to the tab's chapter of the user guide. Texts
  and tooltips that named sections of that document (the dead-time caveat of the efficiency
  correction, the dissociation tile, the co-evaporation, composition and interface explanations)
  name the chapter of the guide instead.
- **The log keeps five files of at most 5 MB (Refs crash report).** Before, four of 2 MB, too
  little for a session of several days with the steps now logged.
- **Copyright notice.** README, "Help → About LIME", `THIRD_PARTY_LICENSES.txt`, `PREVIEW_NOTICE.txt`, the
  installer's metadata and `pyproject.toml` now name the rights holder and the authors: "Copyright (C)
  2018–2026 RWTH Aachen University, I. Institute of Physics (IA). Authors: Jan Köttgen, Jens Keutgen.", and say
  in one sentence, the same in README, About and `THIRD_PARTY_LICENSES.txt` (#128), that LIME grew out of
  EPOSA, which is based on AtomProbeLab. The license stays GPL-3.0-or-later; the AtomProbeLab
  notice is unchanged.
- **Releases come with their source code (Refs #128).** The release workflow attaches
  `lime-apt-<version>-source.zip`, the source code of the tagged commit, beside the installer
  (GPL-3.0-or-later); `packaging/README.md` says it goes on the institute server with the installer.
  The workflow's actions are on their current major versions (checkout v7, setup-uv v10,
  upload-artifact v7, all on Node 24; GitHub had warned that Node 20 is deprecated).

### Fixed

- **Right-click "Plot Options" no longer raises errors (Refs crash report).** pyqtgraph's submenu
  offered alpha, transforms (FFT, log axes, derivative), downsampling, averaging and points for
  every plot; with markers or bars in a plot (meta analysis, multiplicity, decay channels, field)
  most of them raised an error on every change, and on step histograms (mass spectrum, pair
  correlation) transforms and downsampling broke the curve. Only "Grid" is left; a color bar offers
  no "Plot Options" (its menu keeps "Reset color range to auto").
- **Pair correlation, g(r): the bins with g = 0 are in "Export data…" (Refs #118).** On the
  logarithmic axis, which cannot draw them, they were left out of the file as well.
- **Pair correlation, mode 2: the density axis in 1/mm (Refs #118).** The densities of "Multiples vs.
  successive singles" were drawn a thousand times larger, the axis labeled "m1/mm" (an SI prefix of
  the plotting library), on screen and in the exported picture.
- **Pair correlation, mode 2: an empty bin is 0 in "Export data…" (Refs #118).** With the
  logarithmic y-axis the file held the floor at which an empty bin is drawn instead of 0.
- **Saxey data export with tracks: the map is the series "Saxey histogram" (Refs #118)**, not
  "series 1".
- **Correlations, PME profile: no "Color min/max" (Refs #118).** The fields of the 2D histogram's
  color scale stood there without effect.
- **Field: the exported map is named "Field map" (Refs #118)**, not "Detector map", which named a
  map of a top or side view too; the parameters say which view ("Map view").
- **3D volume: the exported profile and 2D map are named "Profile" and "2D map" (Refs #118)**, not
  "PME profile" and "PME map", which named a profile or map of the PMI too (in the file name, the
  export dialog and the parameters); the parameters say which quantity they show.
- **"CSV for Excel (German locale)" describes itself correctly (Refs #118).** Its metadata said
  "comma, point as decimal separator", the line of the standard file.
- **Meta analysis: the tooltips of "Pixel size" and "Local points" (Refs #118)** name the view of
  the local values (top or side) and the atom fractions among them.
- **Texts of the program (Refs #128).** The tooltip of "Margin to surface" no longer gives a result
  measured on one specimen; the explanation of the 3D volume tab no longer names the legacy program
  (only "Help → About LIME" does); the tooltip of "Fix range to 0–1" names the color bar's menu entry
  as it is, "Reset color range to auto" (it said "... to data").
- **At the start the keyboard focus is in the dataset list (Refs #128)**, not on the "Meta analysis"
  entry above it: the arrow keys move through the datasets right away.

## [0.21.0] - 2026-11-20

### Added

- **Interface analysis: isosurface mode with a proxigram per feature.** Besides the plane through the
  points at the threshold ("Mode: Plane", unchanged), "Mode: Isosurface" keeps the curved surface of
  the field at the threshold and splits it into features — connected regions above or below it — for
  clusters, diffuse regions or several boundaries in one dataset. The features are listed with their
  size (voxels, volume, ions), centroid and field value; select one, several or all, and the proxigram
  shows the PME or a concentration over the signed distance to the nearest selected surface (positive
  inside), with the same bins, minimum ions and errors over events as before; optionally one curve per
  feature (up to six), all curves computed in one pass over the ions instead of one pass each
  (noticeably faster with several per-feature curves, identical numbers, at a higher peak memory). Selected features are drawn in color in the 3D view, the others gray, without the field's volume behind them unless "Show PME volume" is switched on (it veils the surfaces). The
  selection is kept when a setting changes the features (a slightly different threshold, voxel size or
  region): the features that stand for the selected ones stay selected, and the hint line says how many
  selected features were not found again. Voxels
  with too few ions or within a margin of the specimen's surface (default 4 nm) do not count; features
  that touch their edge are marked "cut", and the ions at such a cut edge can be left out of the
  proxigram. The isosurface mode has its own smoothing (default 2 nm, since smoothing shrinks small
  features) and a minimum feature size (10 voxels); the view says when fewer than 10 % of the
  specimen's voxels count. The surface can be exported as a binary PLY file (all or the selected
  features, each triangle with its feature's number) and the feature list as CSV; both record the
  settings. Method and accuracy: methods documentation, section 7.6.

### Changed

- **Field, Interface and 3D PME: compact settings in collapsible groups (Closes #113).** The settings of
  these three views took several rows, up to half the window at a narrow width, and the plots got the
  rest. Now the settings changed most often stay in one row (Field: events, quantity shown, pair;
  Interface: mode, field, target species, voxel size, threshold; 3D PME: ions, display, voxel size,
  minimum occupancy) and the others sit in groups below it, closed until opened: Field "Charge
  states", "Background" and "Map and course"; Interface "Grid and smoothing", "Region" (with the
  margin to the surface), "Proxigram", "Display" and, in the isosurface mode only, "Isosurface
  options"; 3D PME "Color", "3D rendering" and "Profile and map". A closed group's header shows
  what is set ("Region: off, margin 4.0 nm", "Proxigram: Local PME, 0.50 nm bins, ±20.0 nm, ..."), and
  a value that differs from its default is bold, in a color that reads in the light, the dark and the
  contrast themes, so no setting in effect is hidden; the tooltip has the whole summary. A click, or
  Space/Enter on the focused header, opens and closes it; which groups are open is remembered per view.
  At 1400 px the settings block is 28 to 42 % lower (Field 129 to 93 px, Interface plane mode 171 to
  99 px, 3D PME 107 to 71 px, measured as the distance to the explanation card). Nothing is computed
  differently, and the remembered settings keep their keys: a state saved before loads unchanged.
- **A decimal point whatever the system language (Closes #112).** On a German Windows the number
  fields showed a decimal comma (and read "1.5" wrongly, "1.000" as 1000), while the exports,
  tables and papers of the field use the point. Number fields now always show and take a decimal
  point; a comma typed or pasted is read as the point (in a decimal field "1,5" is 1.5), and a
  whole-number field refuses a comma and a point instead of reading it as a thousands separator.
  Numbers in tables, matrices and fields carry no thousands separator (a cell copied from a table is
  a plain number: `2547472`, not `2,547,472`); in status lines, messages and tooltips thousands are
  separated by a narrow no-break space (`2 547 472`), never by a comma or a point, so `1,234` no
  longer stands beside `1.5`. The default CSV export had the point already and keeps it; "CSV for
  Excel (German locale)" (semicolon, decimal comma) stays a choice in the save dialog. Only the
  display and the input change, no result. The window language and the other system settings are
  untouched.
- **Number fields: a typed value is taken when the entry is finished.** Typing "0.75" into a field with
  a minimum above zero (the detection efficiency, 0.01 to 1) passes through "0", which is below the
  minimum, and some fields sent the intermediate "0.7" to their view while it was being typed, so a
  recomputation could start with a value the user had not finished typing. Every number field now
  takes its value when the entry is finished (Enter, or the field losing focus) and sends it once;
  the arrows and the mouse wheel still act at once. An entry outside the field's range is limited to
  its nearest end ("0" becomes 0.01) instead of silently returning to the previous value.
- **Interface analysis, plane mode: the plane's normal points to the higher side of the field.** The
  sign of the normal, and with it the direction of the proxigram's distance axis, was left to the fit
  and could flip between runs or after a small change of settings. The distance is now always
  positive on the side where the field (local PME or concentration) is higher, judged by the mean of
  the field within three voxels of the plane on either side; the axis reads "distance to plane
  (+: higher field)". Apart from the mirrored axis the numbers are those of before.
- **Interface analysis, plane mode: margin to the specimen's surface.** The plane mode now leaves out
  the voxels within a margin of the specimen's surface (default 4 nm), as the isosurface mode does:
  their field values no longer enter the isosurface points and the plane fit, and the ions in them no
  longer enter the proxigram. The PME of a specimen's outer shell can differ from its inside, which
  pulled the proxigram's lower plateau down on layered specimens. "Margin to surface" is one control for both modes now (it was a setting of
  the isosurface mode alone; the isosurface mode's own smoothing stays separate). **The default
  results of the plane mode change as a result** (position of the plane, plateaus, number of ions
  in the proxigram); with a margin of 0 they are those of the previous version, bit for bit.

## [0.20.0] - 2026-11-17

### Changed

- **Clear message for an .epos file without multi-hit information.** A file whose ions-per-pulse field
  is empty (all zeros) used to fail with "ipp values inconsistent with record count", which reads like
  a corrupt file. It now says "No multi-hit information in this file", names the empty field(s)
  (ions per pulse, and pulses since last event if that is empty too), says that multi-hit analysis needs
  them and asks for a new export. A file whose ions-per-pulse values do not match its number of records
  (e.g. cut off) says so in plain words, with both counts, and a file size that is not a multiple of 44
  bytes or an empty file get their own messages. Such files are still not loaded; valid files are read
  exactly as before.

- **Explanations and tooltips name no datasets or results of unpublished measurements.** Dataset numbers,
  sample names, measured values and references to internal reports and issues are gone from the
  texts of the views; the statements stay, in general terms ("on some LEAP 5000 XS datasets").
  The tooltip of the exact count in the Saxey unranged-track section no longer gives a time measured on
  one computer; it says the count can take several minutes per formula on large datasets.
- **Windows program: fewer bundled libraries, corrected license notices.** The folder no longer contains
  `MSVCR100.dll` (Visual C++ 2010 runtime), the freeglut and GLE libraries of PyOpenGL, which LIME never
  loads, nor `ucrtbase.dll` and the `api-ms-win-*.dll` files (Windows 10 and later use the system's
  Universal C Runtime, and Windows 10 is the minimum for Qt 6.11). `THIRD_PARTY_LICENSES.txt` names the
  origin of each remaining Microsoft runtime file and the conditions in Python's license, and gives
  Mesa 11.2.2 / LLVM 3.6.2 for the software OpenGL library (`opengl32sw.dll`) with the licenses that
  apply to it (MIT, Boost, University of Illinois/NCSA).
- **The installer refuses Windows older than 10 version 1809.** `MinVersion=10.0.17763` in the installer
  script, as Qt 6.11 requires; on older systems the setup now says so instead of installing a program that
  does not start.
- **Packaging: the program folder is checked before the installer is built.** `packaging/check_dist.py`
  (run by `build.ps1`, so locally and in the GitHub workflow alike) fails the build if the license notices
  are missing, if `MSVCR*.dll`, `ucrtbase.dll`, `api-ms-win-*.dll`, freeglut or GLE libraries are in the
  folder, or if `LICENSE` or `PREVIEW_NOTICE.txt` are missing from the repository.

### Added

- **Preview notice and credit.** `PREVIEW_NOTICE.txt` (installed beside `LICENSE`) asks testers not to pass a
  preview on yet. The README, "Help → About LIME" and `THIRD_PARTY_LICENSES.txt` say that LIME grew out of
  EPOSA and that parts of it go back to AtomProbeLab (Copyright (C) 2016, 2017, 2019, 2020 Andrew J.
  London, as in the files of AtomProbeLab v0.2.4), all under the GPL-3.0.
- **Third-party licenses in the Windows program.** The folder with `LIME.exe` now holds
  `THIRD_PARTY_LICENSES.txt` (every package and library shipped, with version, license and source,
  and what Qt/PySide6 under the LGPL-3.0 requires: source, replaceable DLLs) and the folder
  `licenses` with their license texts. The installer installs both.

## Earlier versions

Development versions before 0.20.0, not documented in detail.
