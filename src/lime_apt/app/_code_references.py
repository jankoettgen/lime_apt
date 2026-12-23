"""Where the numbers of each tab come from: one line per tab for its explanation card (issue #36).

`docs/code_map.md` is the full map (every function involved, per tab); this is its short form,
shown at the end of a tab's explanation so that it can be read off the running program: the
functions that compute what the tab shows and the reference implementation of the same computation
written to be read (`lime_apt.reference`), then a link to the tab's chapter of the user guide
(`docs/user_guide.md`, issue #118). `tests/test_code_map.py` checks that every tab has an entry, that
every name exists and that the map says the same; `tests/test_user_guide.py` that every anchor exists
and heads a chapter of that title.

No Qt import here: the test reads this without the `gui` extra.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CodeReference:
    """`computed_in`: the entry functions in `lime_apt.analysis`; `reference`: the module in
    `lime_apt.reference`; `guide`: the anchor of the tab's chapter (or section) in
    `docs/user_guide.md`, `guide_title` its heading without the number."""

    computed_in: tuple[str, ...]
    reference: str
    guide: str
    guide_title: str

    def line(self) -> str:
        return f"Computed in: {', '.join(self.computed_in)}; reference: {self.reference}"

    def guide_text(self) -> str:
        """The text of the link to the guide."""
        return f"User guide: {self.guide_title}"


# The section "Events split across pulses" of the multiplicity tab has a card of its own.
SPLIT_EVENTS_REFERENCE = CodeReference(
    ("lime_apt.analysis.split_events.split_event_diagnosis",),
    "lime_apt.reference.split_events",
    "multiplicity-split-events",
    "Events split across pulses",
)

# Keyed by the tab title in `main_window.py` (and "Meta analysis", the page above the dataset list).
CODE_REFERENCES: dict[str, CodeReference] = {
    "Mass spectrum": CodeReference(
        ("lime_apt.analysis.spectrum.mass_spectrum",),
        "lime_apt.reference.mass_spectrum",
        "mass-spectrum",
        "Mass spectrum",
    ),
    "Multiplicity statistics": CodeReference(
        (
            "lime_apt.analysis.multiplicity.multiplicity_statistics",
            "lime_apt.analysis.multiplicity.correct_multiplicity_for_efficiency",
            "lime_apt.analysis.dissociation.pme_without_dissociation",
            "lime_apt.analysis.dissociation.pme_without_assigned_channels",
        ),
        "lime_apt.reference.multiplicity",
        "multiplicity",
        "Multiplicity",
    ),
    "Pulse statistics": CodeReference(
        ("lime_apt.analysis.spectrum.pulse_statistics",),
        "lime_apt.reference.pulse_statistics",
        "pulse-statistics",
        "Pulse statistics",
    ),
    "Composition": CodeReference(
        (
            "lime_apt.analysis.composition.molecular_ion_fraction",
            "lime_apt.analysis.composition.mean_fragment_size",
            "lime_apt.analysis.composition.species_distribution",
            "lime_apt.analysis.composition.atomic_composition",
        ),
        "lime_apt.reference.composition",
        "composition",
        "Composition",
    ),
    "Co-evaporation": CodeReference(
        ("lime_apt.analysis.coevaporation.coevaporation_analysis",),
        "lime_apt.reference.coevaporation",
        "coevaporation",
        "Co-evaporation",
    ),
    "Succession": CodeReference(
        ("lime_apt.analysis.succession.successor_matrix",),
        "lime_apt.reference.succession",
        "succession",
        "Succession",
    ),
    "Field": CodeReference(
        (
            "lime_apt.analysis.field.field_map",
            "lime_apt.analysis.field.field_projection_map",
            "lime_apt.analysis.charge_states.charge_state_pairs",
        ),
        "lime_apt.reference.field",
        "field",
        "Field",
    ),
    "Saxey correlation": CodeReference(
        (
            "lime_apt.analysis.correlation.saxey_histogram",
            "lime_apt.analysis.correlation.saxey_correlation_significance",
            "lime_apt.analysis.decay_tracks.decay_channels",
            "lime_apt.analysis.dissociation.decay_channel_excess",
        ),
        "lime_apt.reference.saxey",
        "saxey",
        "Saxey correlation",
    ),
    "Interface analysis": CodeReference(
        (
            "lime_apt.analysis.interface.concentration_volume",
            "lime_apt.analysis.interface.smooth_volume",
            "lime_apt.analysis.interface.isosurface_points",
            "lime_apt.analysis.interface.fit_plane",
            "lime_apt.analysis.interface.concentration_proxigram",
            "lime_apt.analysis.isosurface.find_features",
            "lime_apt.analysis.isosurface.SignedDistance",
        ),
        "lime_apt.reference.interface",
        "interface",
        "Interface",
    ),
    "Correlations": CodeReference(
        (
            "lime_apt.analysis.correlation.correlation_histogram",
            "lime_apt.analysis.multiplicity.multiplicity_profile_by_field",
        ),
        "lime_apt.reference.correlation_histogram",
        "correlations",
        "Correlations",
    ),
    "3D volume": CodeReference(
        (
            "lime_apt.analysis.pme3d.compute_pme3d",
            "lime_apt.analysis.multiplicity.multiplicity_volume",
            "lime_apt.analysis.multiplicity.multiplicity_profile",
            "lime_apt.analysis.multiplicity.multiplicity_map_counts",
            "lime_apt.analysis.multiplicity.molecular_ion_counts",
        ),
        "lime_apt.reference.pme_volume",
        "volume-3d",
        "3D volume",
    ),
    "Dead-time histogram": CodeReference(
        ("lime_apt.analysis.detector.dead_time_histogram",),
        "lime_apt.reference.dead_time",
        "dead-time",
        "Dead time",
    ),
    "Pair correlation g(r)": CodeReference(
        (
            "lime_apt.analysis.detector.pair_correlation",
            "lime_apt.analysis.detector.multiples_vs_successive_singles",
        ),
        "lime_apt.reference.pair_correlation",
        "pair-correlation",
        "Pair correlation",
    ),
    # Not a tab of a dataset: the page above the dataset list (issue #114).
    "Meta analysis": CodeReference(
        (
            "lime_apt.analysis.compare.extract",
            "lime_apt.analysis.compare.local_values",
            "lime_apt.analysis.compare.poly_fit",
            "lime_apt.analysis.compare.q_value",
        ),
        "lime_apt.reference.compare",
        "meta-analysis",
        "Meta analysis",
    ),
}


def code_reference_line(tab: str) -> str:
    """The line for the explanation card of the tab titled `tab`."""
    return CODE_REFERENCES[tab].line()
