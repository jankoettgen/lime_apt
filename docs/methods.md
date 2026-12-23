# Methods and design decisions (moved)

The content of this document is now part of the user guide, [`docs/user_guide.md`](user_guide.md):
one chapter per tab, each with the method behind it, and appendices for what several tabs share
(issue #118). The program opens the guide from Help → User guide.

The changelog, commit messages, issues and study reports refer to the numbered sections of this
document. The table says where each one went. Results of measurements and comparisons with the
old program were left out of the guide; the last full version of this document is in the git
history (`git show 767367e:docs/methods.md`).

| Section | Title | Now in the user guide | Also, or left out |
|---|---|---|---|
| 1 | Architecture | [Architecture](user_guide.md#architecture) |  |
| 1.1 | Why a new implementation and not a further development | [Why a new implementation](user_guide.md#architecture-why) | the comparison with the old program in one sentence |
| 1.2 | Language and dependencies | [Language and dependencies](user_guide.md#architecture-language) |  |
| 1.3 | Separation of library and user interface | [Separation of library and user interface](user_guide.md#architecture-separation) |  |
| 1.4 | License | [License](user_guide.md#architecture-license) |  |
| 2 | Data format and multiplicity convention | [The .epos file and the multiplicity convention](user_guide.md#file-formats-epos) | "Side effect": [Pulses and events](user_guide.md#pulse-statistics-event-index); "Species of an ion": [Species of an ion](user_guide.md#mass-spectrum-species) |
| 3 | Definitions and their ambiguity | [The three variants](user_guide.md#multiplicity-variants) |  |
| 3.1 | Three PME definitions | [The three variants](user_guide.md#multiplicity-variants) | "Local PME of a selection": [Local PME of a selection](user_guide.md#volume-3d-local-pme) |
| 3.2 | PMI | [PMI, the share of molecular ions](user_guide.md#composition-pmi) | "PMI per voxel": [PMI per voxel](user_guide.md#volume-3d-pmi) |
| 3.3 | Comparability between instruments | [Comparability between instruments](user_guide.md#multiplicity-comparability) |  |
| 3.4 | Correction for finite detection efficiency | [Correction for the detection efficiency](user_guide.md#multiplicity-efficiency-correction) |  |
| 3.5 | Events split across pulses (diagnosis) | [Events split across pulses](user_guide.md#multiplicity-split-events) |  |
| 4 | Error calculation | [Statistics: errors over events](user_guide.md#statistics) |  |
| 4.1 | Why the binomial formula is not sufficient | [Why the binomial formula is not sufficient](user_guide.md#statistics-events) |  |
| 4.2 | Two correct procedures | [Two correct procedures](user_guide.md#statistics-procedures) |  |
| 4.3 | What actually dominates | [What actually dominates](user_guide.md#statistics-range-boundaries) |  |
| 4.4 | PME and corrected PME: errors over events (issue #31) | [Errors of the PME, the counts and the corrected PME](user_guide.md#multiplicity-errors) |  |
| 4.5 | Local fractions and composition: errors over events | [Local fractions and composition](user_guide.md#statistics-local) |  |
| 5 | Control groups as a method | [Control groups: event mixing](user_guide.md#controls) |  |
| 5.1 | Pair correlation on the detector | [Pair correlation: method details](user_guide.md#pair-correlation-method) | "Why random positions", "Time window": [Control groups](user_guide.md#controls); "pslep convention": [The pslep convention](user_guide.md#pulse-statistics-pslep); the observation on a measured dataset in general terms |
| 5.2 | Correlation-normalized Saxey histogram | [The correlation-normalized histogram](user_guide.md#saxey-normalized) | "Memory and run time of the control": [Memory and run time of the Saxey control](user_guide.md#architecture-memory) |
| 5.3 | Interpretation of the significance display | [Interpretation of the significance display](user_guide.md#saxey-significance) |  |
| 5.4 | Dissociation: physics and planned procedure | [Dissociation: physics](user_guide.md#saxey-dissociation-physics) |  |
| 5.5 | Dead-time analysis: direct evidence | [Dead-time analysis: direct evidence](user_guide.md#dead-time-evidence) |  |
| 5.6 | Successor matrix: which species follows which (issue #50) | [Succession: method details](user_guide.md#succession-method) |  |
| 5.7 | In-flight dissociation (issue #26) | [In-flight dissociation](user_guide.md#saxey-dissociation) |  |
| 5.7.1 | The track | [The track](user_guide.md#saxey-track) |  |
| 5.7.2 | Channels from the range file | [Channels from the range file](user_guide.md#saxey-channels) |  |
| 5.7.3 | Excess pairs per channel | [Excess pairs per channel](user_guide.md#saxey-excess) |  |
| 5.7.4 | The sector estimate | [The sector estimate](user_guide.md#saxey-sector) |  |
| 5.7.5 | The PME without in-flight dissociation | [The PME without in-flight dissociation](user_guide.md#multiplicity-dissociation) |  |
| 5.7.6 | Tracks whose parent is not in the range file | [Tracks whose parent is not in the range file](user_guide.md#saxey-parent-outside) |  |
| 5.7.7 | Tracks with an unranged fragment (stage B) | [Tracks with an unranged fragment](user_guide.md#saxey-unranged-fragment) |  |
| 6 | Co-evaporation analysis | [Co-evaporation: method details](user_guide.md#coevaporation-method) |  |
| 6.1 | Question and null hypothesis | [Question and null hypothesis](user_guide.md#coevaporation-null) |  |
| 6.2 | Multinomial instead of hypergeometric | [Multinomial instead of hypergeometric](user_guide.md#coevaporation-multinomial) |  |
| 6.3 | The factor $(1-p)$ in the residual | [The factor (1 − p) in the residual](user_guide.md#coevaporation-residual) |  |
| 6.4 | Overall statistic | [Overall statistic](user_guide.md#coevaporation-statistic) |  |
| 6.5 | Error calculation not ported | [Error calculation](user_guide.md#coevaporation-errors) |  |
| 6.6 | Findings on a measured dataset | [Co-evaporation: reading the result](user_guide.md#coevaporation-reading) | the findings on a measured dataset are left out; what they teach about reading the table is kept |
| 7 | Interface analysis and proxigram | [Interface: method details](user_guide.md#interface-method) |  |
| 7.1 | Scalar fields and smoothing | [Scalar fields and smoothing](user_guide.md#interface-fields) |  |
| 7.2 | Why smoothing before the plane fit is necessary | [Why smoothing before the plane fit is necessary](user_guide.md#interface-why-smooth) |  |
| 7.3 | Isosurface without a triangle mesh | [Isosurface without a triangle mesh](user_guide.md#interface-isosurface) |  |
| 7.4 | Plane fit by singular value decomposition | [Plane fit by singular value decomposition](user_guide.md#interface-plane-fit) |  |
| 7.5 | The proxigram itself | [The proxigram itself](user_guide.md#interface-proxigram) |  |
| 7.6 | Isosurface mode | [Isosurface mode](user_guide.md#interface-isosurface-mode) |  |
| 8 | Deliberate deviations from the old code | [Range files](user_guide.md#file-formats-rrng) | the deviations from the old program are left out; what LIME does: [Range files](user_guide.md#file-formats-rrng), [Detector coordinates](user_guide.md#file-formats-dithering) |
| 9 | Validation | [Validation](user_guide.md#validation) | now a summary of how LIME is validated; the comparison with a published value is left out |
| 10 | Negative results | [Negative results](user_guide.md#negative-results) |  |
| 11 | Open points | [Open points](user_guide.md#open-points) |  |
| 12 | 3D volume rendering (local PME and interface fields) | [Volume rendering](user_guide.md#volume-3d-rendering) | without the comparison with the old program |
| 13 | Field from charge state ratios (issue #47) | [Field: method details](user_guide.md#field-method) |  |
| 13.1 | Ratio and field | [Ratio and field](user_guide.md#field-ratio) |  |
| 13.2 | Error | [Error](user_guide.md#field-error) |  |
| 13.3 | Detection of the charge states and pairs | [Detection of the charge states and pairs](user_guide.md#field-detection) |  |
| 13.4 | Field per bin and per ion | [Field per bin and per ion](user_guide.md#field-per-bin) |  |
| 13.5 | Background from sidebands | [Background from sidebands](user_guide.md#field-sidebands) |  |
| 13.6 | Limits | [Limits](user_guide.md#field-limits) |  |
| 13.7 | Validation | [Validation](user_guide.md#field-validation) |  |
| 13.8 | View "Field" | [Field: the parts of the tab in detail](user_guide.md#field-parts) |  |
| 13.9 | Computing on threads, in one pass (issue #91) | [The field: computing on threads, in one pass](user_guide.md#architecture-field-threads) |  |
| 14 | Exporting plots | [Exporting plots and data](user_guide.md#getting-started-export) |  |
| 14.1 | The plot on screen, restyled and set back | [Plot export: the plot on screen, restyled and set back](user_guide.md#architecture-export) |  |
| 14.2 | Units | [Units and sizes](user_guide.md#export-units) |  |
| 14.3 | What is recorded | [What is recorded](user_guide.md#export-recorded) |  |
| 14.4 | Exporting the data (issue #56) | [Exporting the data](user_guide.md#export-data) |  |
| 15 | Remembered view settings | [Remembered settings](user_guide.md#getting-started-remembered) |  |
| 16 | Projections: top and side views (issues #72, #76) | [Projections: top and side views](user_guide.md#volume-3d-projections) |  |
| 16.1 | Definition | [Projections: definition](user_guide.md#volume-3d-projection-definition) |  |
| 16.2 | Pooled local PME per pixel | [Pooled local PME per pixel](user_guide.md#volume-3d-pooled-pme) |  |
| 16.3 | Field per pixel | [Field per pixel of a projection](user_guide.md#field-projection) | in the chapter Field |
| 16.4 | Computing and caching | [Computing and caching](user_guide.md#volume-3d-caching) |  |
| 17 | Meta analysis: several measurements compared (issue #114) | [Meta analysis: method details](user_guide.md#meta-analysis-method) |  |
| 17.1 | One result per measurement | [One result per measurement](user_guide.md#meta-analysis-results) |  |
| 17.2 | Fits | [Fits](user_guide.md#meta-analysis-fits) |  |
| 17.3 | The measure q | [The measure q](user_guide.md#meta-analysis-q) |  |
| 17.4 | Detection efficiency | [Detection efficiency](user_guide.md#meta-analysis-efficiency) |  |
| 17.5 | Session file | [Session file](user_guide.md#meta-analysis-session-file) |  |
| 17.6 | Plot | [Plot](user_guide.md#meta-analysis-plot) |  |
| 17.7 | Validation | [Validation](user_guide.md#meta-analysis-validation) |  |
