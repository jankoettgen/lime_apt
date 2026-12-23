# Code map: from a tab to the computation behind it

For everyone who wants to know how a number or a diagram in LIME comes about. Each tab of the
main window has a section below: the function that starts the analysis, every function involved,
the chapter of the [user guide](user_guide.md) that explains the method, and the **reference
implementation**.

A reference implementation (`lime_apt.reference`, one file per tab in `src/lime_apt/reference/`)
is the same computation written a second time, to be read: NumPy only, the whole dataset at once,
short steps, the formula in the comment. The functions the application really runs
(`lime_apt.analysis`) work through the data in blocks, cache results and can be cancelled, which
makes them hard to follow. `tests/test_reference.py` runs both on the same data and requires the
same result, so what the reference says is what the tab computes. Start reading there.

The end of each tab's explanation card in the program gives the same pointers in short:
"Computed in: ...; reference: ...", and a link "User guide: <chapter>" that opens the chapter.

`tests/test_code_map.py` checks that every tab is listed here and that every name exists.

## Overview

| Tab | View (`lime_apt.app`) | Entry function of the analysis | User guide | Reference |
|---|---|---|---|---|
| Mass spectrum | `lime_apt.app.mass_spectrum_view.MassSpectrumView` | `lime_apt.analysis.spectrum.mass_spectrum` | [Mass spectrum](user_guide.md#mass-spectrum) | `lime_apt.reference.mass_spectrum` |
| Multiplicity statistics | `lime_apt.app.multiplicity_view.MultiplicityView` | `lime_apt.analysis.multiplicity.multiplicity_statistics` | [Multiplicity](user_guide.md#multiplicity) | `lime_apt.reference.multiplicity` |
| Pulse statistics | `lime_apt.app.pulse_statistics_view.PulseStatisticsView` | `lime_apt.analysis.spectrum.pulse_statistics` | [Pulse statistics](user_guide.md#pulse-statistics) | `lime_apt.reference.pulse_statistics` |
| Composition | `lime_apt.app.composition_view.CompositionView` | `lime_apt.analysis.composition.atomic_composition` and three more | [Composition](user_guide.md#composition) | `lime_apt.reference.composition` |
| Co-evaporation | `lime_apt.app.coevaporation_view.CoevaporationView` | `lime_apt.analysis.coevaporation.coevaporation_analysis` | [Co-evaporation](user_guide.md#coevaporation) | `lime_apt.reference.coevaporation` |
| Succession | `lime_apt.app.succession_view.SuccessionView` | `lime_apt.analysis.succession.successor_matrix` | [Succession](user_guide.md#succession) | `lime_apt.reference.succession` |
| Field | `lime_apt.app.field_view.FieldView` | `lime_apt.analysis.field.field_map`, `lime_apt.analysis.field.field_projection_map` | [Field](user_guide.md#field) | `lime_apt.reference.field` |
| Saxey correlation | `lime_apt.app.saxey_view.SaxeyView` | `lime_apt.analysis.correlation.saxey_histogram`, `lime_apt.analysis.correlation.saxey_correlation_significance` | [Saxey correlation](user_guide.md#saxey) | `lime_apt.reference.saxey` |
| Interface analysis | `lime_apt.app.interface_view.InterfaceView` | `lime_apt.analysis.interface.concentration_volume` and four more | [Interface](user_guide.md#interface) | `lime_apt.reference.interface` |
| Correlations | `lime_apt.app.correlations_view.CorrelationsView` | `lime_apt.analysis.correlation.correlation_histogram` | [Correlations](user_guide.md#correlations) | `lime_apt.reference.correlation_histogram` |
| 3D volume | `lime_apt.app.pme_volume_view.PmeVolumeView` | `lime_apt.analysis.pme3d.compute_pme3d`, `lime_apt.analysis.multiplicity.multiplicity_volume`, `lime_apt.analysis.multiplicity.multiplicity_map_counts`, `lime_apt.analysis.multiplicity.molecular_ion_counts` | [3D volume](user_guide.md#volume-3d) | `lime_apt.reference.pme_volume` |
| Dead-time histogram | `lime_apt.app.detector_view.DeadTimeView` | `lime_apt.analysis.detector.dead_time_histogram` | [Dead time](user_guide.md#dead-time) | `lime_apt.reference.dead_time` |
| Pair correlation g(r) | `lime_apt.app.detector_view.PairCorrelationView` | `lime_apt.analysis.detector.pair_correlation`, `lime_apt.analysis.detector.multiples_vs_successive_singles` | [Pair correlation](user_guide.md#pair-correlation) | `lime_apt.reference.pair_correlation` |
| Meta analysis | `lime_apt.app.meta_analysis_view.MetaAnalysisView` | `lime_apt.analysis.compare.extract`, `lime_apt.analysis.compare.poly_fit` | [Meta analysis](user_guide.md#meta-analysis) | `lime_apt.reference.compare` |

Names that do not say what is behind them (the Saxey diagram is in `correlation.py`, both
detector tabs are in `detector_view.py`) are listed at the end.

## Shared building blocks

Used by several tabs; each has a reference of its own.

| What | Fast version | Method | Reference |
|---|---|---|---|
| Reading the file; `mult` and `event` per ion from the first-ion fields, checked by `lime_apt.core.events.first_ion_counts` | `lime_apt.io.epos.read_epos` | [The .epos file](user_guide.md#file-formats-epos) | none (it is the input) |
| Species of every ion from the range file | `lime_apt.io.rrng.read_rrng`, `lime_apt.io.rrng.assign_species` | [The .epos file](user_guide.md#file-formats-epos) | `lime_apt.reference.ranging` |
| All pairs of ions within an event | `lime_apt.core.pairs.event_pairs` | [Method details](user_guide.md#pair-correlation-method) | `lime_apt.reference.pairs.pairs_within_events` |
| Event-mixing control for those pairs | `lime_apt.core.pairs.EventMixingControl` | [Method details](user_guide.md#pair-correlation-method) | `lime_apt.reference.pairs.mixed_pairs` |
| A fraction and its error over events | `lime_apt.analysis.event_ratio.ratio_over_events`, `lime_apt.analysis.event_ratio.ratio_over_event_blocks` | [Two correct procedures](user_guide.md#statistics-procedures), [Errors of the PME, the counts and the corrected PME](user_guide.md#multiplicity-errors), [Local fractions and composition](user_guide.md#statistics-local) | `lime_apt.reference.event_errors.ratio_over_events` |
| Bin number as `np.histogram` assigns it | `lime_apt.analysis.event_ratio.histogram_bin_index` | — | `lime_apt.reference.event_errors.bin_of` |
| Which way depth runs in z | `lime_apt.analysis.depth.depth_direction`, `lime_apt.analysis.depth.profile_over_depth` | — | `lime_apt.reference.pme_volume.profile_over_depth` |
| Walking the ions in blocks of whole events (memory only) | `lime_apt.core.events.event_blocks`, `lime_apt.core.histogram.histogramdd_in_blocks` | — | not needed: the references take all ions at once |
| A projection: top or side view at θ, its coordinates and pixels (field and 3D PME) | `lime_apt.core.projection.Projection`, `lime_apt.analysis.multiplicity.projection_edges`, `lime_apt.core.histogram.count_histograms` | [Projections: top and side views](user_guide.md#volume-3d-projections) | `lime_apt.reference.pme_volume.projected` |
| Pairs kept for the three pair tabs, results kept per setting (speed only) | `lime_apt.app.load_worker.shared_pairs`, `lime_apt.app._result_cache.CachedRunMixin` | — | not needed |

## Mass spectrum

Reference: `lime_apt.reference.mass_spectrum`. Method: [The .epos file](user_guide.md#file-formats-epos) (the data); a histogram needs none.

| Step | Function |
|---|---|
| Started by | `lime_apt.app.mass_spectrum_view.MassSpectrumWorker` |
| Counts per mass bin, Poisson error | `lime_apt.analysis.spectrum.mass_spectrum` |
| Ranges drawn over the spectrum | `lime_apt.io.rrng.read_rrng` (they are drawn as read, nothing is computed) |

## Multiplicity statistics

Reference: `lime_apt.reference.multiplicity`. Method: [The three variants](user_guide.md#multiplicity-variants) (three PME definitions), [Correction for the detection efficiency](user_guide.md#multiplicity-efficiency-correction)
(efficiency), [Errors of the PME, the counts and the corrected PME](user_guide.md#multiplicity-errors) (errors).

| Step | Function |
|---|---|
| Started by | `lime_apt.app.multiplicity_view.MultiplicityWorker` |
| Ions and events per multiplicity, PME | `lime_apt.analysis.multiplicity.multiplicity_statistics` |
| The same over ranged ions, multiplicity of the whole event | `lime_apt.analysis.multiplicity.multiplicity_statistics_ranged_only` |
| The same with the multiplicity counted over ranged ions | `lime_apt.analysis.multiplicity.multiplicity_statistics_reranged` |
| Species of the ions for the two above | `lime_apt.io.rrng.assign_species` |
| Error of the PME over events | `lime_apt.analysis.event_ratio.ratio_over_events` |
| Event counts and PME corrected for the detection efficiency, with their errors | `lime_apt.analysis.multiplicity.correct_multiplicity_for_efficiency` |
| Tile "PME without in-flight dissociation": started by ([The sector estimate](user_guide.md#saxey-sector), [The PME without in-flight dissociation](user_guide.md#multiplicity-dissociation); reference `lime_apt.reference.dissociation.sector_excess`) | `lime_apt.app.multiplicity_view.DissociationWorker` |
| Class of an ion (on a peak line, up or down from the nearest one, inside the span) and the regions of a pair | `lime_apt.analysis.dissociation.IonClassifier`, `PAIR_REGIONS` |
| Pairs off the peaks by direction, real and control, for every multiplicity: the sector estimate | `lime_apt.analysis.dissociation.off_peak_excess` |
| Acceptance of the sector, from random two-body tracks that start at peak crossings | `lime_apt.analysis.dissociation.random_track_acceptance` |
| Decays behind a sector excess, with what the control takes back (reference `decays_from_excess`) | `lime_apt.analysis.dissociation.solve_decays` |
| PME without the decays, for doubles and triples or every multiplicity, before and after the efficiency correction | `lime_apt.analysis.dissociation.pme_without_dissociation` |
| Its large number: the channels rated track-like in "Decay channels" (from the result cache, else counted by the tile with `lime_apt.app.decay_channels_panel.count_decay_channels`) | `lime_apt.analysis.dissociation.assigned_channels` |
| PME without the decays of those channels' tracks (doubles and triples) | `lime_apt.analysis.dissociation.pme_without_assigned_channels` |
| The observed PME with its error over event groups, without a decay channel | `lime_apt.analysis.dissociation.pme_nothing_taken_out` |
| Section "Events split across pulses": started by | `lime_apt.app.split_events_panel.SplitEventsWorker` |
| Whether large bursts are written as two events in consecutive pulses ([Events split across pulses](user_guide.md#multiplicity-split-events); reference `lime_apt.reference.split_events`) | `lime_apt.analysis.split_events.split_event_diagnosis` |

## Pulse statistics

Reference: `lime_apt.reference.pulse_statistics`. Method: [The .epos file](user_guide.md#file-formats-epos) (the pslep convention).

| Step | Function |
|---|---|
| Started by | `lime_apt.app.pulse_statistics_view.PulseStatisticsWorker` |
| Pulse gap per event, ions per pulse | `lime_apt.analysis.spectrum.pulse_statistics` |
| First ion of every event | `lime_apt.core.events.first_ions` |

## Composition

Reference: `lime_apt.reference.composition`. Method: [PMI, the share of molecular ions](user_guide.md#composition-pmi) (PMI), [Local fractions and composition](user_guide.md#statistics-local) (errors over events).

| Step | Function |
|---|---|
| Started by | `lime_apt.app.composition_view.CompositionWorker` |
| Species of every ion | `lime_apt.io.rrng.assign_species` |
| PMI | `lime_apt.analysis.composition.molecular_ion_fraction` |
| Mean atoms per ion | `lime_apt.analysis.composition.mean_fragment_size` |
| Ions per species | `lime_apt.analysis.composition.species_distribution` |
| Atom share per element | `lime_apt.analysis.composition.atomic_composition` |
| Errors over events | `lime_apt.analysis.event_ratio.ratio_over_event_blocks` |

## Co-evaporation

Reference: `lime_apt.reference.coevaporation` (without the p-value). Method: [Method details](user_guide.md#coevaporation-method).

| Step | Function |
|---|---|
| Started by | `lime_apt.app.coevaporation_view.CoevaporationWorker` |
| Species of every ion | `lime_apt.io.rrng.assign_species` |
| Observed and expected combinations, residuals, chi-squared | `lime_apt.analysis.coevaporation.coevaporation_analysis` |

## Succession

Reference: `lime_apt.reference.succession` (the default version over single events; without the
direction differences and the baseline). Method: [Method details](user_guide.md#succession-method).

| Step | Function |
|---|---|
| Started by | `lime_apt.app.succession_view.SuccessionWorker` |
| Species of every ion | `lime_apt.io.rrng.assign_species` |
| The matrix with both controls and the bootstrap errors | `lime_apt.analysis.succession.successor_matrix` |
| First ion and size of every event | `lime_apt.core.pairs.event_starts` |

## Field

Reference: `lime_apt.reference.field` (ratio, errors and field per bin; without the detection of
the charge states, the sideband background and the upper limits). Method: [Method details](user_guide.md#field-method).

| Step | Function |
|---|---|
| Started by | `lime_apt.app._field_compute.PairsWorker`, then `lime_apt.app._field_compute.FieldWorker` |
| Charge state of every range, from the isotope masses | `lime_apt.analysis.charge_states.range_charge_states` |
| Pairs of charge states of one element | `lime_apt.analysis.charge_states.charge_state_pairs` |
| Isotope masses and abundances | `lime_apt.io.isotopes.natural_isotopes` |
| Ratio, errors and field over detector and measurement | `lime_apt.analysis.field.field_map` |
| ... or on the pixels of a top or side view of the reconstruction ([Projections: top and side views](user_guide.md#volume-3d-projections)) | `lime_apt.analysis.field.field_projection_map` |
| Whole measurement, course and map of a pair in one pass over the ions, on threads (the worker's way; issue #91) | `lime_apt.analysis.field.field_map_plan`, `lime_apt.analysis.field.field_projection_map_plan`, `lime_apt.analysis.field.compute_field_maps` |
| The same for a given assignment of ions to bins (one or several binnings at once) | `lime_apt.analysis.field.charge_state_ratio`, `lime_apt.analysis.field.charge_state_ratios` |
| Field from a ratio (equation 14) and its error | `lime_apt.analysis.field.field_from_csr`, `lime_apt.analysis.field.field_error_from_csr` |
| Coefficients a and b of the element | `lime_apt.io.field_coefficients.csr_coefficients_for` |
| Error of the ratio over events (blocks on threads, combined in block order) | `lime_apt.analysis.event_ratio.ratios_in_blocks` |
| Background from sidebands, and what else lies in them | `lime_apt.analysis.field.SidebandBackground`, `lime_apt.analysis.field.sideband_conflicts` |
| Only single or only multiple events; events with several ions of the element left out | `lime_apt.app._field_compute.events_with_several` (selection in the application layer) |
| Depth of the sections of the measurement | `lime_apt.analysis.depth.section_depths` |

## Saxey correlation

Reference: `lime_apt.reference.saxey`, with `lime_apt.reference.pairs`; for the decay channels
`lime_apt.reference.dissociation`. Method: [The correlation-normalized histogram](user_guide.md#saxey-normalized), [Interpretation of the significance display](user_guide.md#saxey-significance), [In-flight dissociation](user_guide.md#saxey-dissociation).

| Step | Function |
|---|---|
| Started by | `lime_apt.app.saxey_view.SaxeyWorker` |
| Pairs of ions within an event | `lime_apt.core.pairs.event_pairs` |
| The diagram: counts over (m1, m2), symmetric | `lime_apt.analysis.correlation.saxey_histogram` |
| Significance over the control | `lime_apt.analysis.correlation.saxey_correlation_significance` |
| The control: random ions of events of the same multiplicity nearby | `lime_apt.core.pairs.EventMixingControl` |
| Decay channels and their tracks ("Show decay tracks", [The track](user_guide.md#saxey-track), [Channels from the range file](user_guide.md#saxey-channels)) | `lime_apt.analysis.decay_tracks.decay_channels`, `lime_apt.analysis.decay_tracks.apparent_mass_to_charge` |
| The tracks' colors per parent, away from the scale's colors, and their rim (issue #103) | `lime_apt.viz.track_palette.track_styles` |
| Started by (section "Decay channels") | `lime_apt.app.decay_channels_panel.DecayChannelWorker` |
| Peak width FWHM/m from single-isotope peaks ([Excess pairs per channel](user_guide.md#saxey-excess)) | `lime_apt.analysis.dissociation.estimate_relative_peak_width` |
| Excess pairs per channel: track, band, node, parent end ([Excess pairs per channel](user_guide.md#saxey-excess); reference `lime_apt.reference.dissociation.channel_excess`) | `lime_apt.analysis.dissociation.decay_channel_excess` |
| Nearest node, parent end and track of every pair | `lime_apt.analysis.dissociation.TrackClassifier` |
| Tracks whose parent is not in the range file: started by ([Tracks whose parent is not in the range file](user_guide.md#saxey-parent-outside)) | `lime_apt.app.decay_channels_panel.CandidateSearchWorker` |
| Their channels, and the search with null samples | `lime_apt.analysis.dissociation.candidate_channels`, `lime_apt.analysis.dissociation.candidate_track_search` |
| Mirror test of each candidate: exact track against its mirror image (study `27_sector_shape.py`) | `lime_apt.analysis.dissociation.mirror_test`, `lime_apt.analysis.dissociation.mirror_curves` |
| Tracks with an unranged fragment, stage B ([Tracks with an unranged fragment](user_guide.md#saxey-unranged-fragment)): pair maps, mask, votes, channel statistic, hits | `lime_apt.analysis.unranged_tracks.pair_maps`, `lime_apt.analysis.unranged_tracks.cell_mask`, `lime_apt.analysis.unranged_tracks.Hough`, `lime_apt.analysis.unranged_tracks.channel_stats`, `lime_apt.analysis.unranged_tracks.search_maps`, `lime_apt.analysis.unranged_tracks.unranged_track_search` |
| Their defaults: m/n range from the doubles' quantiles, elements by their share of the ranged atoms | `lime_apt.analysis.unranged_tracks.doubles_mass_range`, `lime_apt.analysis.unranged_tracks.ranged_atom_shares`, `lime_apt.analysis.unranged_tracks.default_elements`, `lime_apt.app.unranged_tracks_section.UnrangedDefaultsWorker` |
| Their controls and hit list, the workers of the search and of the exact count on request | `lime_apt.app.unranged_tracks_section.UnrangedTracksSection`, `lime_apt.app.unranged_tracks_section.UnrangedTrackWorker`, `lime_apt.app.unranged_tracks_section.ExactCountWorker` |
| One computation per dataset and settings for several requesters (channel count, stage A, stage B) | `lime_apt.app._shared_computations.SharedComputations` (`Dataset.shared`) |

## Interface analysis

Reference: `lime_apt.reference.interface`, with `lime_apt.reference.pme_volume` for PME as the
field. Method: [Method details](user_guide.md#interface-method).

| Step | Function |
|---|---|
| Started by | `lime_apt.app.interface_view.InterfaceWorker`, then `lime_apt.app.interface_view.ProxigramWorker` |
| Species of every ion | `lime_apt.io.rrng.assign_species` |
| Field on a voxel grid: concentration of the target species | `lime_apt.analysis.interface.concentration_volume` |
| ... or local PME | `lime_apt.analysis.multiplicity.multiplicity_volume` |
| Smoothing | `lime_apt.analysis.interface.smooth_volume` |
| Points where the field crosses the threshold | `lime_apt.analysis.interface.isosurface_points` |
| Plane through those points | `lime_apt.analysis.interface.fit_plane` |
| Distance of every ion to the plane | `lime_apt.analysis.interface.signed_distance_to_plane` |
| Proxigram of the concentration | `lime_apt.analysis.interface.concentration_proxigram` |
| Proxigram of the PME | `lime_apt.analysis.multiplicity.multiplicity_proxigram` |
| *Isosurface mode:* started by | `lime_apt.app.interface_view.IsoFeatureWorker`, then `lime_apt.app.interface_view.IsoProxigramWorker` |
| Field, voxels that count (minimum occupancy, margin), smoothing | `lime_apt.analysis.isosurface.isosurface_field` |
| Features: connected regions above or below the threshold | `lime_apt.analysis.isosurface.find_features` |
| Selection carried over to the features of a new computation | `lime_apt.analysis.isosurface.carry_selection` |
| Surface (display, export) | `lime_apt.app._isosurface_mesh.isosurface_mesh`, `lime_apt.analysis.isosurface.surface_mesh` |
| Distance of every ion to the selected features' surface | `lime_apt.analysis.isosurface.SignedDistance` |
| Proxigram of the PME / of the concentration | `lime_apt.analysis.isosurface.multiplicity_feature_proxigram`, `lime_apt.analysis.isosurface.concentration_feature_proxigram` |
| Export of the surface | `lime_apt.io.ply.write_ply` |
| *Cylinder ROI* ([Cylinder ROI](user_guide.md#interface-cylinder); no reference implementation): started by | `lime_apt.app.interface_view.CylinderProfileWorker` |
| The cylinder: which ions are inside, their position along the axis | `lime_apt.analysis.cylinder.Cylinder` |
| Profile of the PME / of the concentration along the axis | `lime_apt.analysis.cylinder.multiplicity_cylinder_profile`, `lime_apt.analysis.cylinder.concentration_cylinder_profile` |
| Where the axis crosses the isosurface (interface markers) | `lime_apt.analysis.cylinder.axis_crossings` |

## Correlations

Reference: `lime_apt.reference.correlation_histogram`. Method: [The .epos file](user_guide.md#file-formats-epos) (pslep), [Local fractions and composition](user_guide.md#statistics-local) (error of the
PME profile).

| Step | Function |
|---|---|
| Started by | `lime_apt.app.correlations_view.CorrelationsWorker` |
| The quantities offered, pulse gap filled in for every ion | `lime_apt.analysis.correlation.epos_correlation_fields` |
| Counts over two quantities | `lime_apt.analysis.correlation.correlation_histogram` |
| PME over one quantity | `lime_apt.analysis.multiplicity.multiplicity_profile_by_field` |
| Depth instead of z | `lime_apt.analysis.depth.depth_direction`, `lime_apt.analysis.depth.profile_over_depth` |

## 3D volume

Reference: `lime_apt.reference.pme_volume`. Method: [The three variants](user_guide.md#multiplicity-variants) (PME), [PMI, the share of molecular ions](user_guide.md#composition-pmi) (PMI), [Local fractions and composition](user_guide.md#statistics-local) (errors), [Volume rendering](user_guide.md#volume-3d-rendering)
(rendering), [Projections: top and side views](user_guide.md#volume-3d-projections) (the 2D map). "Quantity" chooses what the voxels show, the PME or the PMI (issue #122).

| Step | Function |
|---|---|
| Started by | `lime_apt.app.pme_volume_view.PmeVolumeWorker`; for the 2D map `lime_apt.app.pme_volume_view.PmeMapWorker` |
| Species of every ion, for a selection of ions ("Ions": a species, unranged) | `lime_apt.io.rrng.assign_species` |
| PME per voxel, of all ions or of a selection: the 3D PME kernel, free of the GUI (issue #147) | `lime_apt.analysis.pme3d.compute_pme3d` (counts: `lime_apt.analysis.multiplicity.multiplicity_counts`; from counts kept: `lime_apt.analysis.pme3d.pme3d_from_counts`) |
| ... with its error per voxel (not in the tab) | `lime_apt.analysis.multiplicity.multiplicity_volume` |
| Multiplicity per ion from what a file stores (first-ion counts, or pulse numbers) | `lime_apt.core.events.multiplicity_from_ions_per_pulse`, `lime_apt.core.events.multiplicity_from_pulses` |
| PMI per voxel: ranged ions and those of a molecular species (the sets of the Composition tab's PMI, `lime_apt.analysis.composition.ranged_and_molecular`), same grid | `lime_apt.analysis.multiplicity.molecular_ion_counts` (volume from the counts: `multiplicity_volume_from_counts`) |
| Profile along one axis | `lime_apt.analysis.multiplicity.multiplicity_profile` |
| 2D map of the PMI | `lime_apt.analysis.multiplicity.molecular_ion_map_counts` |
| 2D map: pooled PME per pixel of a projection, and its pooled profile | `lime_apt.analysis.multiplicity.multiplicity_map_counts`, `lime_apt.analysis.multiplicity.multiplicity_map_from_counts`, `lime_apt.analysis.multiplicity.multiplicity_map_profile` |
| Depth instead of z | `lime_apt.analysis.depth.depth_direction`, `lime_apt.analysis.depth.profile_over_depth` |

## Dead-time histogram

Reference: `lime_apt.reference.dead_time`, with `lime_apt.reference.pairs`. Method: [Dead-time analysis: direct evidence](user_guide.md#dead-time-evidence).

| Step | Function |
|---|---|
| Started by | `lime_apt.app.detector_view.DeadTimeWorker` |
| Pairs of ions within an event | `lime_apt.core.pairs.event_pairs` |
| Counts over distance and time-of-flight difference | `lime_apt.analysis.detector.dead_time_histogram` |

## Pair correlation g(r)

Reference: `lime_apt.reference.pair_correlation`, with `lime_apt.reference.pairs`. Method: [Method details](user_guide.md#pair-correlation-method).

| Step | Function |
|---|---|
| Started by | `lime_apt.app.detector_view.PairCorrelationWorker` |
| Pairs of ions within an event | `lime_apt.core.pairs.event_pairs` |
| Pairs of a multiplicity range | `lime_apt.analysis.detector.pairs_in_multiplicity_range` |
| Mode 1: g(r) against the event-mixing control | `lime_apt.analysis.detector.pair_correlation` |
| The control | `lime_apt.core.pairs.EventMixingControl` |
| Mode 2: multiples against successive singles | `lime_apt.analysis.detector.multiples_vs_successive_singles` |
| Pairs of successive single events | `lime_apt.analysis.detector.successive_single_pairs` |

## Names that mislead

One module was renamed with issue #36: `analysis/fields.py` (the interface analysis) is now
`lime_apt.analysis.interface`, so that it is no longer one letter from `lime_apt.analysis.field`
(the field in V/nm). Nothing else was renamed; this list is for searching.

| Looking for | It is in | Why one looks elsewhere |
|---|---|---|
| The Saxey diagram | `lime_apt.analysis.correlation` | The module is named after the general idea; the tab "Correlations" is a different analysis in the same file (`lime_apt.analysis.correlation.correlation_histogram`). `lime_apt.viz.saxey` only draws. |
| Pair correlation g(r), dead-time histogram | `lime_apt.analysis.detector` and `lime_apt.app.detector_view` | Named after the detector plane, not after either tab; one view file holds both tabs. |
| The control of g(r) and of the Saxey significance | `lime_apt.core.pairs` | Not in `lime_apt.analysis`, and not in the module of either analysis. |
| The field (V/nm) | `lime_apt.analysis.field` | The interface analysis also speaks of "fields": there they are scalar fields (concentration, PME) on a voxel grid, in `lime_apt.analysis.interface`. |
| PME proxigram | `lime_apt.analysis.multiplicity` | The concentration proxigram is in `lime_apt.analysis.interface`, the PME proxigram with the other local PME. |
| 3D PME volume, PME over a quantity, PME proxigram | `lime_apt.analysis.multiplicity` | The module of the multiplicity table also holds everything that is a local PME. |
| Pulse statistics | `lime_apt.analysis.spectrum` | Shares a file with the mass spectrum; pulse gaps are no spectrum. |
| Errors of all fractions | `lime_apt.analysis.event_ratio` | The name says "ratio", not "error". |
| Depth axis | `lime_apt.analysis.depth` | An axis convention, used by three tabs, in the analysis layer. |
| Species assignment (ranging) | `lime_apt.io.rrng.assign_species` | A computation over all ions in the input layer. |
| Which events the field uses | `lime_apt.app._field_compute` | A selection of events (`events_with_several`) in the application layer, which otherwise only displays. |
| Tests against saved MATLAB output | `tests/test_reference_multiplicity.py` and its two neighbors | "reference" there means the legacy output, not `lime_apt.reference`; the tests of the latter are in `tests/test_reference.py`. |

## Meta analysis

Not a tab of a dataset: the page reached through the entry above the dataset list (issue #114). It
reads its own files, one after the other. Reference: `lime_apt.reference.compare` (local values from
the counts, the fits from the normal equations, q); the mean values are those of the other tabs,
whose references apply. Method: [Method details](user_guide.md#meta-analysis-method).

| Step | Function |
|---|---|
| Started by | `lime_apt.app.meta_analysis_view.MetaExtractWorker` (and `lime_apt.app.meta_analysis_view.PairScanWorker` for the pairs of the range files) |
| Every pair of a range file, on the chosen or proposed isotopes | `lime_apt.analysis.charge_states.charge_state_pairs`, `lime_apt.analysis.charge_states.suggested_isotopes`, `lime_apt.analysis.charge_states.restrict_pair` |
| Mean values, local counts, the field of every pair of one measurement | `lime_apt.analysis.compare.extract` |
| The field of some pairs alone (another isotope choice) | `lime_apt.analysis.compare.extract_fields` |
| PME and its error over events | `lime_apt.analysis.multiplicity.multiplicity_statistics` |
| PMI, mean fragment size, atom fractions | `lime_apt.analysis.composition.molecular_ion_fraction`, `lime_apt.analysis.composition.mean_fragment_size`, `lime_apt.analysis.composition.atomic_composition` |
| Field of every pair, of the whole measurement and per pixel, in one pass | `lime_apt.analysis.field.field_map_plan`, `lime_apt.analysis.field.field_projection_map_plan`, `lime_apt.analysis.field.compute_field_maps_for_pairs`, `lime_apt.analysis.field.charge_state_ratios_for_pairs` |
| Counts per pixel for PME and PMI | `lime_apt.analysis.multiplicity.multiplicity_map_counts`, `lime_apt.analysis.multiplicity.molecular_ion_map_counts`, `lime_apt.analysis.multiplicity.projection_edges` |
| Atoms of every element per pixel (local atom fraction of the decomposed composition) | `lime_apt.analysis.multiplicity.atom_map_counts`, `lime_apt.analysis.composition.element_atoms` |
| Projection of the local values (top or side view at θ) | `lime_apt.core.projection.Projection`, `lime_apt.app._projection_control.ProjectionControl` |
| Efficiency-corrected PME | `lime_apt.analysis.compare.corrected_pme`, `lime_apt.analysis.multiplicity.correct_multiplicity_for_efficiency` |
| Values for the axes, local values with the minimum occupancy | `lime_apt.analysis.compare.mean_value`, `lime_apt.analysis.compare.local_values`, `lime_apt.analysis.compare.local_points` |
| Fits, R², adjusted R², q, curvature | `lime_apt.analysis.compare.poly_fit`, `lime_apt.analysis.compare.q_value`, `lime_apt.analysis.compare.curvature_sign` |
| Session file and table | `lime_apt.io.compare_session.save_session`, `lime_apt.io.compare_session.load_session`, `lime_apt.io.compare_session.measurement_table` |
