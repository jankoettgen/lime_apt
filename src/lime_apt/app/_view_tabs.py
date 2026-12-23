"""The tabs of a dataset's views (issue #92): their order, groups, titles and tooltips, in one place.

The order is the order of `VIEW_TABS`; the three groups are told apart by a gap and a thin line
between them (`_tab_bar.GroupedTabBar`), without a heading of their own: a heading would cost width in
a bar that is already tight, and the gaps plus the tooltips say what belongs together. A view is
identified by its class name (also in what is remembered between sessions), never by its position
or its title.

No analysis logic here (see "Code conventions" in CONTRIBUTING.md).
"""

from __future__ import annotations

from dataclasses import dataclass

# The groups, in order. The names are not shown; they are what the tests and the report call them.
GROUP_SPECTRUM_AND_EVENTS = "Spectrum & events"
GROUP_CORRELATIONS = "Correlations"
GROUP_SPATIAL = "Spatial"
GROUPS = (GROUP_SPECTRUM_AND_EVENTS, GROUP_CORRELATIONS, GROUP_SPATIAL)


@dataclass(frozen=True)
class ViewTab:
    view: str  # class name of the view
    title: str  # the tab's text: short, so that the titles fit the bar as long as possible
    name: str  # the full name of the view, for the tooltip
    group: str
    summary: str  # one sentence for the tooltip: what the view shows

    @property
    def tooltip(self) -> str:
        return f"{self.name} — {self.summary}"


VIEW_TABS = (
    ViewTab("MassSpectrumView", "Mass spectrum", "Mass spectrum", GROUP_SPECTRUM_AND_EVENTS,
            "Number of ions per bin of the mass-to-charge ratio, with the ranges drawn in."),
    ViewTab("CompositionView", "Composition", "Composition", GROUP_SPECTRUM_AND_EVENTS,
            "Composition of the ranged ions: by multiplicity, fragment size, species and element."),
    ViewTab("MultiplicityView", "Multiplicity", "Multiplicity statistics", GROUP_SPECTRUM_AND_EVENTS,
            "How many ions arrive per pulse, and the share of ions in multiple events."),
    ViewTab("PulseStatisticsView", "Pulse statistics", "Pulse statistics", GROUP_SPECTRUM_AND_EVENTS,
            "Distribution of the pulse gaps between consecutive events."),
    ViewTab("DeadTimeView", "Dead time", "Dead-time histogram", GROUP_SPECTRUM_AND_EVENTS,
            "Same-event pairs by distance and time-of-flight difference; dead time leaves a gap at small differences."),
    ViewTab("SaxeyView", "Saxey", "Saxey correlation", GROUP_CORRELATIONS,
            "Symmetrized histogram of mass-to-charge pairs within multiple events."),
    ViewTab("CorrelationsView", "Correlations", "Correlations", GROUP_CORRELATIONS,
            "2D histogram of any two per-ion quantities against each other."),
    ViewTab("PairCorrelationView", "Pair correlation", "Pair correlation g(r)", GROUP_CORRELATIONS,
            "Distances between ions of the same multiple event, relative to ions of different events."),
    ViewTab("CoevaporationView", "Co-evaporation", "Co-evaporation", GROUP_CORRELATIONS,
            "Observed versus expected species combinations in events of the selected multiplicity."),
    ViewTab("SuccessionView", "Succession", "Succession", GROUP_CORRELATIONS,
            "Which species follows which in the next event, how soon and how close, each against a control."),
    ViewTab("FieldView", "Field", "Field", GROUP_SPATIAL,
            "Evaporation field estimated from charge state ratios, over the detector and over time."),
    ViewTab("InterfaceView", "Interface", "Interface analysis", GROUP_SPATIAL,
            "Interfaces by a fitted plane or isosurface features, with a proxigram or a profile along a cylinder."),
    ViewTab("PmeVolumeView", "3D volume", "3D volume", GROUP_SPATIAL,
            "Local share of ions in multiple events (PME) or of molecular ions (PMI) on a 3D voxel grid, with a profile along an axis."),
)  # fmt: skip

TAB_BY_VIEW = {tab.view: tab for tab in VIEW_TABS}

# The titles `window/active_tab` stored up to 0.17.0 (the tabs' full names, and "Correlation histogram"
# for the view that is called "Correlations" now) -> the class of the view; it is remembered by class now.
LEGACY_TITLES = {tab.name: tab.view for tab in VIEW_TABS} | {"Correlation histogram": "CorrelationsView"}


def group_starts() -> list[int]:
    """The positions of the tabs that begin a group after the first."""
    return [i for i in range(1, len(VIEW_TABS)) if VIEW_TABS[i].group != VIEW_TABS[i - 1].group]
