"""Multiplicity statistics view: ion-based bar chart plus a counts/PME table.

Runs `lime_apt.analysis.multiplicity` functions on a `QThread` (see
"Code conventions" in CONTRIBUTING.md); this module only calls those functions
and `lime_apt.io.rrng.assign_species`, and displays the result, no
analysis logic of its own.

The "ranged_only"/"reranged" variants assign species from
`dataset.effective_ranges`, not `dataset.ranges` — a species deselected in
`species_selector_view.SpeciesSelectorView` is excluded from both exactly
as if its ranges were removed from the file (`refresh_species_selection`,
called by `main_window.py` when the selection changes).

PME and the corrected PME are shown as two `ValueTile`s at the top right, outside
the plot (issue #31), as "value ± error" rounded to the error
(`format_value_with_error`). The uncertainties are the ones the analysis gives, taken
over events (see `MultiplicityStatistics`): `pme_err`, and for the corrected PME the
quadratic sum of its efficiency and statistical parts, both named in the tile's tooltip.

The table's ion-count errors are over events too (`m * sqrt(events)`); fractions below
0.01 % are shown with two significant digits rather than as "0.00%" (`_format_fraction`).

The optional efficiency correction (checkbox plus ε/n_max controls) runs
`lime_apt.analysis.multiplicity.correct_multiplicity_for_efficiency`
directly on the GUI thread rather than through `MultiplicityWorker` — see
`_update_correction` for why that is still under the limit above which a computation needs a
`QThread` (more than a fraction of a second).

The corrected counts are shown with what is known about their reliability (issue #28): each with its statistical error, in the table column
"Events (corr.)" and as error bars; those above "Reliable up to m" (default
`_DEFAULT_RELIABLE_UP_TO`) dashed in the chart and gray in parentheses in the table; negative
ones highlighted in the table and marked by a triangle on the chart's axis, and named in a notice
above the chart if they are more than `_NEGATIVE_NOTICE_SIGMAS` errors below zero or at a
multiplicity marked as reliable. The y axis is framed for the observed bars and the reliable
corrected ones; a not reliable bar that would reach beyond it is cut off at the top and marked
there. Below the chart and the table sits the collapsible section "Events split across pulses"
(`split_events_panel.py`): a diagnosis of whether large bursts were written as two events in
consecutive pulses. It is computed only while it is expanded, by `SplitEventsWorker`, always over
all ions whatever the variant, and changes nothing shown above it. Chart, table and section sit
in `_ContentScroll`: expanded, the chart with the table and the section each keep a minimum
height, and the view scrolls vertically where the window is too small for both.

The tile "PME without in-flight dissociation" (issues #26 part 4, #95, #98) appears with its
checkbox. Its numbers come from `lime_apt.analysis.dissociation` in `DissociationWorker` (an
attribute of this view, as every worker). The large number (a follow-up of #95) is PME' with
only the track excess of the channels rated track-like in the Saxey view's "Decay channels" taken
out (`assigned_channels`, `pme_without_assigned_channels`), its ± marked "stat.", the line below
it "without the assigned decay channels"; without a decay channel in the ranges in use, or none
rated track-like, nothing is taken out (`pme_nothing_taken_out`, the observed PME) and the line
says which. It does not wait for a click in the Saxey view: when "Decay channels" has no result at
the tile's FWHM/m in the dataset's result cache (`decay_result_key`), the worker counts the
channels itself after the sector (`shared_decay_count`: the section's own computation, at most
once at a time for both views, issue #94; its own
control), stores the result under the section's key and `decay_result_ready` announces it (the
main window connects it to the Saxey view's `refresh_decay_from_cache`); the other way round the
Saxey view's `decay_result_ready` reaches `refresh_assigned_channels`. Meanwhile the tile shows the
status and, once the sector is done (`sector_ready`), the sector value. "Cancel" beside the tile's
controls stops the worker; the tile then stays cancelled for these settings until "Compute".

Below the large number: the corrected value (with the efficiency correction), "whole sector excess
taken out (upper estimate)" -- PME' with the decays of the sector in doubles and triples taken out
(`off_peak_excess` against all ranges of the file, the acceptance of random tracks from peak
crossings `random_track_acceptance`, `pme_without_dissociation`) -- and a hint line: none unless
the sector moves the PME by more than `HINT_SIGMAS` statistical errors (a significance of the doubles'
excess alone would have put a hint on a dataset with a few more pairs than expected), then "largely shared delays" if "both heavier" is more than `DELAY_SHARE` of the
doubles' excess off the peaks, else "may include correlated pairs". The line on events of four or
more ions and the share "both heavier" head the tooltip under "Further values", followed by the
explanations and the systematics of the sector value (without example values).
The counts and the acceptance are kept in the dataset's result cache by peak width and species
selection, so a change of ε only redoes PME'. FWHM/m is the dataset's (`Dataset.peak_width`, issue
#98): the field and its "Auto" show and change the value the Saxey view's "Decay channels" uses
too, a change in either shows in the other at once. Only for "All ions": in the ranged variants
the fragments lie outside the ranges and are counted otherwise. Which tracks the "Show" marks draw
does not enter.

The view decides nothing about the numbers: which counts are negative and how
large their errors are comes from the analysis; the limit is a display setting.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QPalette
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lime_apt.analysis.decay_tracks import decay_channels
from lime_apt.analysis.dissociation import (
    DIRECTIONS,
    NODE_RADIUS,
    VETO,
    acceptance_mass_range,
    assigned_channels,
    estimate_relative_peak_width,
    off_peak_excess,
    pme_nothing_taken_out,
    pme_without_assigned_channels,
    pme_without_dissociation,
    random_track_acceptance,
)
from lime_apt.analysis.multiplicity import (
    EfficiencyCorrectedMultiplicity,
    MultiplicityStatistics,
    correct_multiplicity_for_efficiency,
    multiplicity_statistics,
    multiplicity_statistics_ranged_only,
    multiplicity_statistics_reranged,
)
from lime_apt.app._busy import BusyThread, CancellableBusyThread
from lime_apt.app._compute_when_shown import ComputeWhenShownMixin
from lime_apt.app._error_common import ErrorBanner
from lime_apt.app._explanation_common import CollapsibleExplanation
from lime_apt.app._gl_volume_common import wrap_controls_row
from lime_apt.app._layout_metrics import (
    PADDING,
    PanelBackground,
    page_layout,
    panel_splitter,
)
from lime_apt.app._number_fields import DoubleSpinBox, SpinBox
from lime_apt.app._plot_common import (
    ZOOM_TIP,
    IntegerTickAxisItem,
    LegendSample,
    on_theme_changed,
    pan_with_right_drag,
    reset_on_double_click,
    restyle_view,
    theme_color,
)
from lime_apt.app._plot_data import annotate_export
from lime_apt.app._plot_export import (
    control_parameters,
    limit_export_marker_width,
    register_plot,
)
from lime_apt.app._result_cache import species_assignment_key
from lime_apt.app._shown_result import result_cleared, result_shown
from lime_apt.app._table_copy import install_table_copy
from lime_apt.app._value_tile_common import ValueTile, format_value_with_error
from lime_apt.app._view_settings import ViewSettings
from lime_apt.app.decay_channels_panel import TITLE as DECAY_CHANNELS_TITLE
from lime_apt.app.decay_channels_panel import (
    decay_result_key,
    shared_decay_count,
)
from lime_apt.app.load_worker import shared_pairs
from lime_apt.app.split_events_panel import SplitEventsPanel, SplitEventsWorker
from lime_apt.core.number_format import format_number
from lime_apt.core.pairs import CONTROL_MIXES, Cancelled
from lime_apt.io.rrng import assign_species

_VARIANTS = {
    "all": (
        "All ions (true multiplicity)",
        "True multiplicity of every event, counted over all ions regardless of ranging.",
        (
            "True multiplicity over all ions, regardless of ranging: the "
            "number of ions each evaporation event actually produced."
        ),
    ),
    "ranged_only": (
        "Ranged ions only (true multiplicity)",
        "True multiplicity of every event, counted over ranged ions only.",
        (
            "Events keep their true, as-measured size; only unranged ions are excluded from the "
            "count."
        ),
    ),
    "reranged": (
        "Reranged (from ranged ions alone)",
        "Approximate multiplicity, recomputed from each event's ranged ions alone.",
        (
            "Multiplicity recomputed from ranged ions alone: events are "
            "reclassified by how many of their own ions are ranged. Only an "
            "approximation of the true evaporation multiplicity, biased low by "
            "dissociation products that fall outside any range."
        ),
    ),
}

# CONTRIBUTING.md, "Code conventions": a sane starting point, not a fact about
# whichever dataset happens to be loaded — the user must confirm it applies.
_DEFAULT_EFFICIENCY = 0.80  # LEAP 5000 XS
_DEFAULT_EFFICIENCY_ERR = 0.02
# Up to this multiplicity the corrected counts of the two LEAP 5000 XS runs of the study of
# issue #28 (not published) agree within 2 % whichever way the upper end
# of the distribution is treated; above it they do not.
_DEFAULT_RELIABLE_UP_TO = 4
# A negative corrected count raises the notice above the chart only if it lies more than this
# many statistical errors below zero (or at a multiplicity marked as reliable). Within three
# errors a negative count is what counting noise produces at a small true count; it stays
# marked in the table and the chart, but is no sign that the distribution does not fit the model.
_NEGATIVE_NOTICE_SIGMAS = 3.0
# The y axis ends this far above the tallest bar it is framed for.
_Y_HEADROOM = 1.05
# The legend of the corrected values stands in the top right corner of the plot area, this far (in
# pixels, in points in an export) from its edges; the data keep `_LEGEND_GAP` clear of its lower edge.
_LEGEND_MARGIN = 10
_LEGEND_GAP = 6
# The legend takes at most this fraction of the plot area's height from the data (a very small plot).
_LEGEND_MAX_FRACTION = 0.6
# A legend that would take more is set tighter first: margins and space between the rows (issue #132).
_LEGEND_COMPACT_MARGIN = 1
_LEGEND_COMPACT_ROW_SPACING = -5
# Where an entry of the legend is wrapped (issue #132): at a space, but not beside "=" (a value stays
# with its symbol).
_LEGEND_BREAK = re.compile(r"(?<!=) (?!=)")
_LEGEND_MISFIT = (
    "The legend does not fit into the plot area at this size and may cover data: make the frame "
    'larger or the font smaller, or untick "Legend".'
)

_DEAD_TIME_CAVEAT = (
    "This correction assumes each ion of an event is lost independently, "
    "which detector dead time violates: ions from the same event tend to "
    "arrive close together, and the detector preferentially loses one of "
    "two closely-spaced hits (user guide: Dead time, "
    "\"Dead-time analysis: direct evidence\"). That loss is correlated, not "
    "independent, and the correlation is strongest exactly where "
    "multiplicity is highest, so this correction systematically "
    "underestimates the true loss — and therefore the true PME — at high "
    "multiplicities. Treat the corrected high-multiplicity counts and PME "
    "as lower limits of the true values, not exact figures; this bias is "
    "systematic and not part of the stated uncertainty."
)

_N_MAX_TOOLTIP = (
    "Largest true multiplicity considered by the correction. Must be at "
    "least the largest observed multiplicity; any true multiplicity above "
    "it is implicitly assumed not to occur. Too small a value truncates "
    "the corrected distribution at the top, underestimating high-"
    "multiplicity counts and PME on top of the dead-time bias below."
)


_RELIABLE_TOOLTIP = (
    "Corrected counts above this multiplicity are marked as not reliable: dashed in the chart, "
    "gray and in parentheses in the table. The correction amplifies any step at the upper end "
    "of the observed distribution, with alternating sign, over the three or four multiplicities "
    "below it. Some LEAP 5000 XS datasets have such a step at m = 8, and their corrected "
    "counts hold only up to m = 4. This setting changes the marking, not the "
    "numbers, and not the corrected PME."
)

_CORRECTED_COUNTS_EXPLANATION = (
    "Corrected counts (outlined bars; table column \"Events (corr.)\") are the numbers of events "
    "before the detection losses. Their error is the counting noise of the observed events "
    "carried through the correction. It shows the noise, not the distortion by a step at the "
    "upper end of the observed distribution: the correction amplifies such a step, with "
    "alternating sign, over the three or four multiplicities below it, by far more than this "
    "error. Some LEAP 5000 XS datasets have a step at m = 8, "
    "and their corrected counts hold only up to about m = 4. Counts above "
    "\"Reliable up to m\" are therefore drawn dashed and shown gray in parentheses.\n\n"
    "A negative corrected count is highlighted and marked by a triangle on the axis. Within a "
    "few errors of zero it is noise; many errors below zero it says that the observed "
    "distribution does not fit the model of independent losses (a step or a limit at its "
    "upper end), and a notice above the chart names it (more than 3 errors below zero, or at a "
    "multiplicity marked as reliable). The y axis is framed for the observed bars and the "
    "reliable corrected ones; a dashed bar that would reach beyond it is cut off at the top and "
    "marked by a triangle there, which shows the value when the mouse rests on it. The legend "
    "in the chart names each of these kinds of bars and markers while the result has one.\n\n"
    "The corrected PME is robust against this: with the step at m = 8 it changes by well under "
    "one percentage point, about as much as its error from ε."
)

_UNRELIABLE_CELL_TOOLTIP = (
    "Not reliable: above \"Reliable up to m\" = {limit}. A step at the upper end of the observed "
    "distribution distorts the corrected counts here by far more than the error shown, which "
    "is the counting noise only."
)
_NEGATIVE_CELL_TOOLTIP = (
    "Negative: {sigmas:.1f} statistical errors below zero. No event count can be negative. "
    "Within a few errors of zero this is noise; far below it, the observed distribution does "
    "not fit the model of independent losses (a step or a limit at its upper end)."
)
_CORRECTED_CELL_TOOLTIP = (
    "Events of this multiplicity before the detection losses, ± the counting noise of the "
    "observed events carried through the correction."
)

_ERRORS_EXPLANATION = (
    "The uncertainties are calculated over events, not ions, because the ions of one event "
    "are not independent: an ion count of multiplicity m has the error m × √(events), an "
    "event count √(events), and the PME the standard error of a ratio over events. The "
    "corrected PME's uncertainty is the quadratic sum of the part from the uncertainty of ε "
    "and the statistical part of the observed events."
)

_PME_TOOLTIP = (
    "PME, the probability of multiple events: the fraction of ions that belong to multiple "
    "events. The uncertainty is its statistical standard error, taken over events rather "
    "than ions, since the ions of one event are not independent (ratio estimator over "
    "events, see the user guide: appendix A). Bursts that the acquisition wrote as two events "
    "(section \"Events split across pulses\" below) make the PME slightly too low, by well under "
    "one percentage point; the uncertainty does not include that."
)

_CORRECTED_PME_TOOLTIP = (
    "PME corrected for the detection efficiency (independent-loss model; shown once "
    "'Correct for detection efficiency' is on). The uncertainty is the quadratic sum of two "
    "parts: the uncertainty of ε (half the spread of the PME at ε ± its uncertainty) "
    "and the statistical error of the observed events, propagated through the correction. "
    "The corrected PME is robust against a step at the upper end of the observed distribution, "
    "which makes the single corrected counts unreliable: with the step at m = 8 it changes by "
    "well under one percentage point. "
    "Bursts that the acquisition wrote as two events (section \"Events split across pulses\" "
    "below) make it slightly too low, by well under one percentage "
    "point, less than its error from ε. "
    "Neither part of the uncertainty includes the dead-time bias: " + _DEAD_TIME_CAVEAT
)

_TABLE_HEADERS = [
    ("Mult.", "Multiplicity of the event."),
    (
        "Ions",
        (
            "Ions in events of this multiplicity. The error is taken over events, "
            "m × √(events), since the ions of one event are not independent."
        ),
    ),
    ("Ion frac.", "Fraction of all ions."),
    ("Events", "Events of this multiplicity, with the Poisson error √(events)."),
    ("Event frac.", "Fraction of all events."),
]
_CORRECTED_HEADER = (
    "Events (corr.)",
    (
        "Events of this multiplicity corrected for the detection efficiency, ± their "
        "statistical error (the counting noise of the observed events carried through the "
        "correction; not the distortion by a step at the upper end). Gray in parentheses: above "
        "\"Reliable up to m\". Highlighted: negative."
    ),
)

_DISSOCIATION_CAPTION = "PME without in-flight dissociation (estimate)"
_DISSOCIATION_TOOLTIP = (
    "An estimate of the PME without molecular ions that split in flight into two charged fragments "
    "(user guide: Saxey correlation, \"In-flight dissociation\"). Such a split turns one detected ion into two, so a single event becomes a "
    "double and a double a triple; a decayed double counts as a single event, a decayed triple as a "
    "double. Neither value of the tile is sure to lie above or below the true one: each rests on "
    "assumptions of its own. The ± of both values is statistical only.\n\n"
    "The large number, \"without the assigned decay channels\": only the decays of the channels rated "
    f"track-like in \"{DECAY_CHANNELS_TITLE}\" (Saxey view) taken out -- their corrected track excess, "
    "summed over the doubles and, for the same channels, over the triples. If the channels are not "
    "counted yet at this FWHM/m the tile counts them itself, with the same computation as "
    f"\"{DECAY_CHANNELS_TITLE}\", and both views share the result. Which tracks the \"Show\" marks draw "
    "does not matter. The channel sums are corrected for acceptance step by step along each track (the "
    "excess of a step divided by the share of it visible beside the peak lines); steps less than half "
    "visible are left out, not extrapolated, and nothing else is divided, so no acceptance for the "
    "whole dataset enters. On synthetic data the sum over the channels is right to about 10 %. It tends "
    "to take out too few decays: decays at the nodes, candidate channels whose parent is not in the "
    "range file, the excess off the peaks away from the assigned tracks and the part of each decay the "
    "event-mixing control takes back are not in it. Without a decay channel in the range file, or none "
    "rated track-like, nothing is taken out: the large number is the observed PME.\n\n"
    "The value below it, \"whole sector excess taken out (upper estimate)\": the decays behind all excess pairs of the sector "
    "taken out of the doubles and triples. The two fragments of a decay land between their own peaks: "
    "one heavier, one lighter than its peak. The sector: pairs off the peak lines and the nodes "
    f"(neither ion within {VETO:g} FWHM of a range, not both within {NODE_RADIUS:g} FWHM of one), both "
    "ions between the lowest and the highest peak line of the range file, and, seen from the crossing "
    "of the peak lines nearest to them, one ion heavier and one lighter; real minus the event-mixing "
    "control, summed with sign. The excess becomes decays by dividing it by the acceptance, the share "
    "of a two-body track that lies in the sector (the mean over 3000 random tracks that start at "
    "crossings of this dataset's peak lines, decays spread evenly in α between 0.05 and 0.95; α: the "
    "share of the tip potential still ahead at the decay, 1 at the tip), less what the control takes "
    "back: it keeps every ion's own mass, so the fragments appear in its pairs too. Everything "
    "correlated that lies in the sector is taken out, decay or not, so this value takes out more than "
    "the large number. Pairs with both ions heavier are not counted: most of them are pairs late "
    "together (correlated delayed evaporation), though about an eighth of a random decay track lies "
    "there too.\n\n"
    "Systematics of the sector value: the "
    "acceptance depends on the geometry of the tracks. The channels that are really there have a share "
    "of their own, which differs from that of random tracks; depending on the assumed acceptance the "
    "value moves by a fraction of a percentage point around its middle. And pairs delayed together fall into the sector too "
    "(an ion delayed more than halfway to the next peak line counts as lighter): on some datasets they "
    "are a small share of the doubles' sector excess, on others a large part of it, and of the triples'. Where such pairs make up the sector the value is not a number of decays but of "
    "the antidiagonal correlated excess. Pairs with an ion on a peak that is not ranged are counted "
    "too (a few percent of the sector excess on a chalcogenide dataset). Missing from it: decays right at the tip (both "
    "fragments at their own peaks, α above 0.95; with a short lifetime most decays) and decays with a "
    "fragment that is not ranged or lies outside the span of the peak lines.\n\n"
    "The line below the numbers: only where taking out the whole sector excess moves the PME by more "
    "than 3 times its statistical error. It reads \"sector excess largely shared delays, not decays\" when the "
    "pairs with both ions heavier (late together) are more than a third of the doubles' excess off the "
    "peaks; otherwise \"sector may include correlated pairs that are not decays\".\n\n"
    "Under \"Further values\": the sector's decays taken out of the events of every multiplicity, the "
    "line \"incl. events of four or more ions\". It depends on a model: decays in the same event are "
    "taken as independent of each other, and the other ions of an event as independent of the decays "
    "and of each other. The data do not bear the latter out: pairs of ions off the peaks occur several "
    "times as often in the real events as in the control on a chalcogenide dataset. Doubles have no other ions and "
    "triples one, so it matters little there; from four ions on it carries the result. From about six "
    "ions on an event also holds several decays whose fragments pair with each other, and the number "
    "is rather too high; where the multiplicity distribution has a step (at 8 and 9 ions in the "
    "chalcogenide datasets: events cut off there) the control compares cut events. A multiplicity is "
    "left out, and listed below with the reason, if fewer than half its events find a partner of the "
    "same multiplicity in the control or if its excess is larger than any number of decays explains."
    "\n\nOnly for \"All ions\". Slow on large datasets: every multiplicity is mixed against its own "
    "control, and counting the decay channels takes minutes on large datasets; the button beside the "
    "tile's controls cancels it."
)
# the tile's lines
ASSIGNED_LINE = "without the assigned decay channels"
NO_CHANNEL_LINE = "no decay channel in the ranges"
NONE_TRACK_LIKE_LINE = f"no decay channel rated track-like in {DECAY_CHANNELS_TITLE}"
SECTOR_LINE = "whole sector excess taken out (upper estimate)"
HINT_DELAYS = "sector excess largely shared delays, not decays – see tooltip"
HINT_CORRELATED = "sector may include correlated pairs that are not decays – see tooltip"
# above this many statistical errors the sector moves the PME, and the tile has a hint line
HINT_SIGMAS = 3.0
# above this share of the doubles' excess off the peaks, "both heavier" makes it "shared delays"
DELAY_SHARE = 1 / 3
SECTOR_STATUS = "computing the sector (every multiplicity against its event-mixing control) …"
COUNTING_STATUS = f"counting the decay channels (as \"{DECAY_CHANNELS_TITLE}\" in the Saxey view) …"
MULTIPLICITY_ORIGIN = "Multiplicity view"


def counting_elsewhere_status(origin: str) -> str:
    """The tile's status while it waits for a count of the channels another view started."""
    return f"counting the decay channels in the {origin} …"
CANCELLED_STATUS = "cancelled: \"Compute\" starts it again"
# what the tile's large number's ± is
STATISTICAL_ONLY = "stat."
# the values not in the tile head its tooltip under FURTHER_VALUES
FURTHER_VALUES = "Further values"
LARGE_EVENTS_LINE = "incl. events of four or more ions, model-dependent"
_DIRECTION_NAMES = {
    "sector": "one heavier, one lighter (the sector)",
    "both up": "both heavier",
    "both down": "both lighter",
    "outside span": "one heavier, one lighter with an ion outside the span of the peak lines",
}


def _multiplicity_list(labels) -> str:
    """Multiplicity class labels as a short list: runs of consecutive multiplicities as "4\u201311"."""
    runs: list[list[str]] = []
    for label in labels:
        if runs and label.isdigit() and runs[-1][-1].isdigit() and int(label) == int(runs[-1][-1]) + 1:
            runs[-1].append(label)
        else:
            runs.append([label])
    return ", ".join(run[0] if len(run) == 1 else f"{run[0]}\u2013{run[-1]}" if len(run) > 2 else ", ".join(run) for run in runs)


def _m(label: str) -> str:
    """A multiplicity class in a sentence: "m = 7", and "m > 12" for the open class."""
    return f"m {label[0]} {label[1:]}" if label.startswith(">") else f"m = {label}"


def _direction_text(excess, multiplicity_class: int) -> str:
    """The excess off the peaks of one multiplicity class by direction, with shares."""
    parts = []
    for name in DIRECTIONS:
        share = excess.share(name, multiplicity_class)
        parts.append(
            f"{_DIRECTION_NAMES[name]} {excess.value(name, multiplicity_class).value:+.0f}"
            + (f" ({share * 100:.0f} %)" if share is not None else "")
        )
    return ", ".join(parts)


def _large_event_text(every) -> str:
    """The tooltip's lines on events of four or more ions: decays and saturation per multiplicity,
    and the multiplicities left out with the reason."""
    counted = [c for c in every.classes if c.counted and c.label not in ("2", "3")]
    lines = []
    if counted:
        lines.append(
            "Events of four or more ions (model-dependent), decays per multiplicity: "
            + "; ".join(
                f"{_m(c.label)}: {c.decays:.0f} \u00b1 {c.decays_err:.0f} in {format_number(c.events, grouped=True)} events (saturation {c.saturation:.2f})"
                for c in counted
            )
            + ". Saturation: the excess over the largest excess any number of decays gives; near 1 the "
            "decays are no longer determined. From about m = 6 on the numbers are rather too high "
            "(several decays per event); mind the step of the multiplicity distribution (m = 8/9 in "
            "the chalcogenide datasets)."
        )
    else:
        lines.append("Events of four or more ions: none counted.")
    if every.excluded:
        lines.append("Not counted, only listed: " + "; ".join(f"{_m(c.label)} ({c.reason})" for c in every.excluded) + ".")
    return "\n\n".join(lines)


_DISSOCIATION_CHECK_TOOLTIP = (
    "Show the tile \"PME without in-flight dissociation\": the PME with the decays of the assigned "
    f"decay channels taken out (counted as in \"{DECAY_CHANNELS_TITLE}\" if they are not yet), and the "
    "value with the whole sector excess taken out (see its tooltip). Slow on large datasets."
)
_DISSOCIATION_CANCEL_TOOLTIP = (
    "\"Cancel\" stops the tile's computation (the sector and, if they are not counted yet at this "
    f"FWHM/m, the decay channels); \"Compute\" starts it again. A count of \"{DECAY_CHANNELS_TITLE}\" "
    "the tile finished is kept and shared with the Saxey view."
)
_DISSOCIATION_WIDTH_TOOLTIP = (
    "Relative peak width FWHM/m, the unit of the peak-line and node exclusions of the estimate. "
    "Estimated from the dataset (median of the single-isotope peaks of atomic ions) unless entered "
    "(\"auto\" at the lowest step, or \"Auto\"). It is the same value as the peak width F of "
    "\"Decay channels\" in the Saxey view: a change in either shows in the other. Not remembered, it "
    "belongs to the dataset."
)

_VARIANT_TOOLTIP_NO_RANGES = (
    "Only 'All ions' is available: the ranged variants need a range file, and none is "
    "loaded for this dataset."
)
_VARIANT_TOOLTIP = "Which ions and which multiplicity the statistics are counted over."


def _format_fraction(fraction: float) -> str:
    """A fraction as a percentage with two decimals, or two significant digits below 0.01 %
    (e.g. "0.0028%"), so a small but nonzero share never reads as "0.00%"."""
    percent = fraction * 100
    if percent == 0 or percent >= 0.01:
        return f"{percent:.2f}%"
    decimals = -math.floor(math.log10(percent)) + 1
    return f"{percent:.{decimals}f}%"


class _CachedSector(tuple):
    """`(excess, acceptance)` of the tile in the dataset's result cache, with the size of its arrays."""

    def __new__(cls, excess, acceptance):
        return super().__new__(cls, (excess, acceptance))

    def cache_nbytes(self) -> int:
        return self[0].cache_nbytes()


class DissociationWorker(CancellableBusyThread):
    """The sector counts and the acceptance (unless given) and the PME values of the tile "PME
    without in-flight dissociation". Emits `sector_ready` with `(key, estimate, excess, acceptance,
    results)` once the sector is done, before "Decay channels" is counted (with `count`), and
    `finished_result` with `(key, estimate, excess, acceptance, results, counted, assigned)` at the
    end. `results` is the `PmeWithoutDissociation` of (the sector's decays in doubles and triples,
    those in events of every multiplicity, the sector excess of doubles and triples without
    acceptance correction and take-back, nothing taken out); `assigned` that of the assigned
    channels of `decay` (a `(DecayChannelExcess, channel numbers)`; None without one). With `count`
    (the channels) "Decay channels" is counted here first, at the tile's FWHM/m; `counted` is that
    result (else None)."""

    sector_ready = Signal(object)
    counting_elsewhere = Signal(str)  # the count already runs for another view: it is waited for
    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(self, dataset, pairs, rel_fwhm, estimate, cached, efficiency, key, decay=None, count=None, parent=None) -> None:
        super().__init__(parent)
        self._dataset = dataset
        self._pairs = pairs
        self._rel_fwhm = rel_fwhm
        self._estimate = estimate
        self._cached = cached  # (excess, acceptance) or None
        self._efficiency = efficiency  # (eps, eps_err, n_max) or None
        self._key = key
        self._decay = decay
        self._count = count

    def run(self) -> None:
        epos = self._dataset.epos
        try:
            estimate = self._estimate
            rel_fwhm = self._rel_fwhm
            if rel_fwhm is None:
                if estimate is None:
                    estimate = estimate_relative_peak_width(epos.m_n, self._dataset.ranges)
                rel_fwhm = estimate.value
            if rel_fwhm is None:
                self.finished_result.emit((self._key, estimate, None, None, None, None, None))
                return
            if self._cached is not None:
                excess, acceptance = self._cached
            else:
                channels = decay_channels(self._dataset.effective_ranges).channels
                mass_range = acceptance_mass_range(self._dataset.ranges, channels)
                acceptance = random_track_acceptance(self._dataset.ranges, rel_fwhm, mass_range)
                excess = off_peak_excess(
                    epos.m_n, epos.event, epos.mult, self._dataset.ranges, rel_fwhm,
                    window=100, mixes=CONTROL_MIXES, seed=0, cancel=self.cancel_event,
                )  # fmt: skip
            efficiency = {} if self._efficiency is None else dict(zip(("efficiency", "efficiency_err", "n_max"), self._efficiency, strict=True))
            results = (
                pme_without_dissociation(epos.mult, epos.event, excess, acceptance, **efficiency),
                pme_without_dissociation(epos.mult, epos.event, excess, acceptance, max_multiplicity=None, **efficiency),
                pme_without_dissociation(epos.mult, epos.event, excess, None, take_back=False, **efficiency),
                pme_nothing_taken_out(epos.mult, epos.event, **efficiency),
            )
            assigned = counted = None
            decay = self._decay
            if self._count is not None:
                if self.cancel_event.is_set():
                    raise Cancelled
                self.sector_ready.emit((self._key, estimate, excess, acceptance, results))
                # at most one count per dataset and settings, shared with the Saxey view (issue #94)
                counted = shared_decay_count(
                    self._dataset, self._key[2][1], MULTIPLICITY_ORIGIN, self._pairs, self._count, rel_fwhm, self.cancel_event,
                    self.counting_elsewhere.emit,
                )  # fmt: skip
                decay = (counted, assigned_channels(counted))
            if decay is not None:
                assigned = pme_without_assigned_channels(epos.mult, epos.event, decay[0], decay[1], **efficiency)
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if self.cancel_event.is_set():
            self.cancelled.emit()
            return
        self.finished_result.emit((self._key, estimate, excess, acceptance, results, counted, assigned))


class MultiplicityWorker(BusyThread):
    """Computes a `MultiplicityStatistics` off the GUI thread for the chosen variant."""

    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(self, dataset, variant: str, parent=None) -> None:
        super().__init__(parent)
        self._dataset = dataset
        self._variant = variant

    def run(self) -> None:
        try:
            epos = self._dataset.epos
            ranges = self._dataset.effective_ranges
            if self._variant == "all" or ranges is None:
                result = multiplicity_statistics(epos.mult, epos.event)
            else:
                species_index = assign_species(epos.m_n, ranges, on_overlap="mark")
                if self._variant == "ranged_only":
                    result = multiplicity_statistics_ranged_only(epos.mult, epos.event, species_index)
                else:
                    result = multiplicity_statistics_reranged(epos.mult, epos.event, species_index)
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        self.finished_result.emit(result)


# Height the chart with the table keeps while the section "Events split across pulses" is
# expanded; collapsed, they take whatever the window gives them, as before.
CHART_MIN_HEIGHT_EXPANDED = 350


class _ContentScroll(QScrollArea):
    """The chart with the table and, below it, the section "Events split across pulses", scrolling
    vertically while the section is expanded.

    Expanded, the three would share the height of the window and none would be readable. So the
    chart with the table then keeps `CHART_MIN_HEIGHT_EXPANDED` and the section its own minimum
    (`split_events_panel.EXPANDED_MIN_HEIGHT`), and what does not fit scrolls. Collapsed there is
    nothing to scroll: the vertical scroll bar is off and the content fills the viewport. There is
    never a horizontal scroll bar; the area is at least as wide as its content needs.

    Its own minimum height is that of the collapsed state whatever the state, so that expanding
    the section does not raise the minimum size of the main window (a view's minimum size is
    the main window's minimum size)."""

    def __init__(self, chart: QWidget, panel: SplitEventsPanel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._chart = chart
        self._panel = panel
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.addWidget(chart, 1)
        content_layout.addWidget(panel)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(True)
        self.setWidget(content)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.viewport().setAutoFillBackground(False)
        content.setAutoFillBackground(False)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_section_expanded(self, expanded: bool) -> None:
        self._chart.setMinimumHeight(CHART_MIN_HEIGHT_EXPANDED if expanded else 0)
        self.widget().layout().setStretchFactor(self._panel, 1 if expanded else 0)
        self.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded if expanded else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

    def scroll_to_section(self) -> None:
        """Bring the section's header to the top of the viewport, as far as there is to scroll."""
        self.widget().layout().activate()
        self.verticalScrollBar().setValue(self._panel.y())

    def minimumSizeHint(self) -> QSize:
        content = self.widget()
        height = (
            self._chart.minimumSizeHint().height()
            + content.layout().spacing()
            + self._panel.collapsed_height()
        )
        # room for the vertical scroll bar beside the content, which is not scrolled sideways
        width = content.minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width()
        return QSize(width, height)


class MultiplicityView(ComputeWhenShownMixin, QWidget):
    """Ion-based multiplicity bar chart and a counts/PME table for one dataset."""

    EXPORT_VIEW_TITLE = "Multiplicity statistics"
    # The tile counted "Decay channels" and stored the result: the Saxey view shows it from the cache
    # (connected by the main window to `SaxeyView.refresh_decay_from_cache`).
    decay_result_ready = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._dataset = None
        self._worker: MultiplicityWorker | None = None
        self._last_result: MultiplicityStatistics | None = None
        self._last_corrected: EfficiencyCorrectedMultiplicity | None = None
        self._negative_markers: pg.ScatterPlotItem | None = None
        self._cut_markers: pg.ScatterPlotItem | None = None
        self._split_worker: SplitEventsWorker | None = None
        # The tile "PME without in-flight dissociation" (issue #26, part 4).
        self._dissociation_worker: DissociationWorker | None = None
        self._counting_lines: list[str] = []
        self._dissociation_worker_key: tuple | None = None
        self._dissociation_restart = False
        self._dissociation_seen_width: float | None = None  # the dataset's entered F last acted on
        self._dissociation_done_key: tuple | None = None  # the request whose result is on display
        self._dissociation_shown: tuple | None = None  # (key, excess, acceptance, results) on display
        # the request cancelled with the tile's button: not started again until "Compute"
        self._dissociation_cancelled_key: tuple | None = None
        # PME' of the assigned channels on display, (numbers, PmeWithoutDissociation), or None.
        self._assigned_shown: tuple | None = None
        self._channel_labels: tuple | None = None  # (species key, channels of the effective ranges)
        # (dataset, window) of the diagnosis shown in the panel, so that it is computed once.
        self._split_shown_for: tuple | None = None

        self._variant_combo = QComboBox()
        for key, (label, _, _) in _VARIANTS.items():
            self._variant_combo.addItem(label, userData=key)
        self._variant_combo.currentIndexChanged.connect(self._on_variant_changed)

        # Remembered across sessions (`_view_settings`): the variant, whether to correct and the
        # window of the split-event diagnosis. Not the detection efficiency, its uncertainty, n_max
        # or "Reliable up to m": they belong to the dataset and its instrument (n_max is at least
        # its largest multiplicity), see CONTRIBUTING.md, "Code conventions".
        self._view_settings = ViewSettings(self)
        self._view_settings.add_control("variant", self._variant_combo)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Variant:"))
        controls.addWidget(self._variant_combo)
        controls.addWidget(self._view_settings.reset_button())
        controls.addStretch()

        self._explanation_label = CollapsibleExplanation()
        self._explanation_label.set_code_reference("Multiplicity statistics")

        self._error_banner = ErrorBanner()
        # Separate from `_error_banner` (a failed `MultiplicityWorker`): the
        # correction is recomputed on every control change and from
        # `_on_result`, and clears its own notice each time — sharing one
        # banner would let a successful correction wipe a worker failure's.
        self._correction_error_banner = ErrorBanner()

        self._correction_checkbox =QCheckBox("Correct for detection efficiency")
        self._correction_checkbox.setToolTip(_DEAD_TIME_CAVEAT)
        self._correction_checkbox.toggled.connect(self._on_correction_toggled)
        self._view_settings.add_control("efficiency_correction", self._correction_checkbox)

        self._efficiency_spin = DoubleSpinBox()
        self._efficiency_spin.setRange(0.01, 1.00)
        self._efficiency_spin.setSingleStep(0.01)
        self._efficiency_spin.setDecimals(2)
        self._efficiency_spin.setValue(_DEFAULT_EFFICIENCY)
        self._efficiency_spin.setToolTip(
            "Detection efficiency ε (user guide: Multiplicity, \"Comparability between instruments\"): "
            "0.80 for a LEAP 5000 XS, 0.55 for a LEAP 4000 X Si. A dataset "
            "property, not a global instrument setting — check which "
            "instrument recorded this dataset before relying on the default."
        )
        self._efficiency_spin.valueChanged.connect(self._update_correction)

        self._efficiency_err_spin = DoubleSpinBox()
        self._efficiency_err_spin.setRange(0.00, 1.00)
        self._efficiency_err_spin.setSingleStep(0.01)
        self._efficiency_err_spin.setDecimals(2)
        self._efficiency_err_spin.setValue(_DEFAULT_EFFICIENCY_ERR)
        self._efficiency_err_spin.setToolTip(
            "Uncertainty in ε. Propagated into the corrected PME's "
            "uncertainty by recomputing the correction at ε ∓ this value "
            "and taking half the resulting spread; that part is added in "
            "quadrature to the statistical error of the observed events."
        )
        self._efficiency_err_spin.valueChanged.connect(self._update_correction)

        self._n_max_spin = SpinBox()
        self._n_max_spin.setRange(1, 10_000)
        self._n_max_spin.setValue(1)
        self._n_max_spin.setToolTip(_N_MAX_TOOLTIP)
        self._n_max_spin.valueChanged.connect(self._update_correction)

        self._reliable_spin = SpinBox()
        self._reliable_spin.setRange(1, 10_000)
        self._reliable_spin.setValue(_DEFAULT_RELIABLE_UP_TO)
        self._reliable_spin.setToolTip(_RELIABLE_TOOLTIP)
        self._reliable_spin.valueChanged.connect(self._update_correction)

        # Names the negative corrected counts; hidden while there are none.
        self._negative_notice = QLabel()
        self._negative_notice.setWordWrap(True)
        self._negative_notice.setVisible(False)
        self._negative_background = PanelBackground(self._negative_notice, None)  # its color comes with the theme

        correction_controls = QHBoxLayout()
        correction_controls.addWidget(self._correction_checkbox)
        correction_controls.addWidget(QLabel("ε:"))
        correction_controls.addWidget(self._efficiency_spin)
        correction_controls.addWidget(QLabel("± "))
        correction_controls.addWidget(self._efficiency_err_spin)
        correction_controls.addWidget(QLabel("n_max:"))
        correction_controls.addWidget(self._n_max_spin)
        correction_controls.addWidget(QLabel("Reliable up to m:"))
        correction_controls.addWidget(self._reliable_spin)
        correction_controls.addStretch()

        self._dissociation_checkbox = QCheckBox("Estimate PME without in-flight dissociation (slow)")
        self._dissociation_checkbox.setToolTip(_DISSOCIATION_CHECK_TOOLTIP)
        self._dissociation_checkbox.toggled.connect(self._on_dissociation_toggled)
        self._view_settings.add_control("dissociation_estimate", self._dissociation_checkbox)
        self._dissociation_width_spin = DoubleSpinBox()
        self._dissociation_width_spin.setRange(0.1, 50.0)
        self._dissociation_width_spin.setDecimals(2)
        self._dissociation_width_spin.setSingleStep(0.1)
        self._dissociation_width_spin.setSuffix(" \u00d710\u207b\u00b3")
        self._dissociation_width_spin.setSpecialValueText("auto")
        self._dissociation_width_spin.setKeyboardTracking(False)
        self._dissociation_width_spin.setToolTip(_DISSOCIATION_WIDTH_TOOLTIP)
        self._dissociation_width_spin.valueChanged.connect(self._on_dissociation_width_edited)
        self._dissociation_width_label = QLabel("FWHM/m:")
        self._dissociation_auto_button = QPushButton("Auto")
        self._dissociation_auto_button.setToolTip(
            "Use the peak width estimated from the dataset again (here and in \"Decay channels\")."
        )
        self._dissociation_auto_button.clicked.connect(self._on_dissociation_auto)
        # Shown while the tile computes ("Cancel") and after a cancel ("Compute"); hidden otherwise.
        self._dissociation_cancel_button = QPushButton("Cancel")
        self._dissociation_cancel_button.setToolTip(_DISSOCIATION_CANCEL_TOOLTIP)
        self._dissociation_cancel_button.clicked.connect(self._on_dissociation_cancel_clicked)
        self._dissociation_cancel_button.setVisible(False)
        dissociation_controls = QHBoxLayout()
        dissociation_controls.addWidget(self._dissociation_checkbox)
        dissociation_controls.addWidget(self._dissociation_width_label)
        dissociation_controls.addWidget(self._dissociation_width_spin)
        dissociation_controls.addWidget(self._dissociation_auto_button)
        dissociation_controls.addWidget(self._dissociation_cancel_button)
        dissociation_controls.addStretch()

        self._set_correction_controls_enabled(False)

        # Ticks from multiplicity 1: the range starts at 0 (`_position_view`), the quantity at 1.
        self._plot = pg.PlotWidget(axisItems={"bottom": IntegerTickAxisItem("bottom", minimum=1)})
        self._plot.setLabel("bottom", "multiplicity")
        self._plot.setLabel("left", "count (ions)")
        self._plot.setToolTip(ZOOM_TIP)
        self._plot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # The legend names the corrected values once they are drawn (issue #86); see `_fit_legend`
        # for how it keeps clear of the data.
        self._legend = self._plot.addLegend(offset=(-_LEGEND_MARGIN, _LEGEND_MARGIN), sampleType=LegendSample)
        self._legend.setVisible(False)
        self._legend_boxes: list[tuple[float, float, float]] = []  # (x low, x high, top) of what is drawn
        self._legend_misfit = False  # the legend is too large for the plot area (`_fit_legend`)
        self._legend_compact = False  # its rows are set tighter (`_compact_legend`)
        self._legend_margins = self._legend.layout.getContentsMargins()
        self._legend_row_spacing = self._legend.layout.verticalSpacing()
        self._framed: tuple[float, float] | None = None  # the x end and the y end `_position_view` set
        self._framed_y: list[float] = []  # the y ends this view set (the plot is not zoomed while it is one)
        self._plot.getViewBox().sigResized.connect(self._on_view_box_resized)
        reset_on_double_click(self._plot.getViewBox(), self._plot.getViewBox().autoRange)
        pan_with_right_drag(self._plot.getViewBox())

        self._table = QTableWidget()
        install_table_copy(self._table)  # Ctrl+C / Copy: the selected cells as text (issue #118)
        self._table.setColumnCount(5)
        self._table.setHorizontalHeaderLabels([label for label, _ in _TABLE_HEADERS])
        for col, (_, tooltip) in enumerate(_TABLE_HEADERS):
            self._table.horizontalHeaderItem(col).setToolTip(tooltip)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        self._table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        # Headline numbers, top right above the plot and separate from it (issue #31).
        self._pme_tile = ValueTile("PME")
        self._pme_tile.setToolTip(_PME_TOOLTIP)
        self._corrected_pme_tile = ValueTile("PME (corrected)")
        self._corrected_pme_tile.setToolTip(_CORRECTED_PME_TOOLTIP)
        tiles = QHBoxLayout()
        tiles.setContentsMargins(0, 0, 0, 0)
        tiles.addWidget(self._pme_tile)
        tiles.addWidget(self._corrected_pme_tile)
        self._dissociation_tile = ValueTile(_DISSOCIATION_CAPTION)
        self._dissociation_tile.setToolTip(_DISSOCIATION_TOOLTIP)
        self._dissociation_tile.setVisible(False)
        tiles.addWidget(self._dissociation_tile)

        right = QWidget()
        self._table_pane = right
        right.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(self._table)

        splitter = panel_splitter(QSplitter(Qt.Orientation.Horizontal))
        splitter.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        splitter.addWidget(self._plot)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)

        # The control rows wrap (`wrap_controls_row`) in the space left of the tiles, which
        # stay at the top right.
        top = QHBoxLayout()
        top.addWidget(wrap_controls_row(controls, correction_controls, dissociation_controls), 1)
        top.addLayout(tiles)
        top.setAlignment(tiles, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)

        layout = page_layout(self)
        layout.addLayout(top)
        layout.addWidget(self._error_banner)
        layout.addWidget(self._correction_error_banner)
        layout.addWidget(self._negative_notice)
        layout.addWidget(self._explanation_label)

        self._split_panel = SplitEventsPanel(self)
        self._split_panel.remember_settings(self._view_settings)
        register_plot(
            self, self._plot, "Multiplicity distribution", after_layout=self._fit_legend,
            save_layout=self._save_legend_layout, warning=self._export_warning,
        )  # fmt: skip
        self._split_panel.register_plots(self)
        self._split_panel.expanded_changed.connect(self._on_split_expanded)
        self._split_panel.window_changed.connect(self._recompute_split)
        self._content_scroll = _ContentScroll(splitter, self._split_panel, self)
        layout.addWidget(self._content_scroll, 1)
        # Scrolls to the section once the layout has taken in that it was expanded. A timer of
        # the view, not `QTimer.singleShot`, which would outlive the view.
        self._scroll_to_split_timer = QTimer(self)
        self._scroll_to_split_timer.setSingleShot(True)
        self._scroll_to_split_timer.setInterval(0)
        self._scroll_to_split_timer.timeout.connect(self._content_scroll.scroll_to_section)

        on_theme_changed(self._apply_theme)
        self._apply_theme()
        self._view_settings.restore()
        self._update_dissociation_controls()

    def plot_parameters(self) -> dict:
        """The settings that determine the bar chart (issue #27, `_plot_export`). The detection
        efficiency is recorded whether or not the correction is shown: it is a property of the
        dataset (CONTRIBUTING.md, "Code conventions")."""
        return control_parameters([
            ("Variant", self._variant_combo),
            ("Correct for detection efficiency", self._correction_checkbox),
            ("detection efficiency ε", self._efficiency_spin),
            ("uncertainty of ε", self._efficiency_err_spin),
            ("n_max", self._n_max_spin),
            ("Reliable up to m", self._reliable_spin),
        ]) | self._dissociation_parameters()

    def _dissociation_parameters(self) -> dict:
        """What the tile "PME without in-flight dissociation" was computed with (if shown)."""
        out = {"Estimate PME without in-flight dissociation": self._dissociation_checkbox.isChecked()}
        if not self._dissociation_checkbox.isChecked() or self._dissociation_shown is None:
            return out
        _key, excess, acceptance, results = self._dissociation_shown
        main, every, uncorrected, _observed = results
        big, _line = self._large_value()
        doubles, triples = excess.value("sector", 0), excess.value("sector", 1)
        share = excess.share("both up", 0)
        large = {c.label: c.decays for c in every.classes if c.counted and c.label not in ("2", "3")}
        if self._assigned_shown is None:
            channels = "none (no decay channel in the ranges)"
        else:
            numbers = self._assigned_shown[0]
            channels = ", ".join(map(str, numbers)) if numbers else "none rated track-like"
        out.update({
            "dissociation: FWHM/m": self._dissociation_used_width(),
            "dissociation: peak-line veto [FWHM]": VETO,
            "dissociation: node zones [FWHM]": NODE_RADIUS,
            "dissociation: multiplicities": (
                "doubles, triples and all larger events together, each against its own event-mixing control "
                "(window 100, 10 mixes, seed 0)"
            ),
            "dissociation: assigned channels": channels,
            "dissociation: PME without the assigned decay channels": big.pme,
            "dissociation: PME without the assigned decay channels error": big.pme_err,
            "dissociation: assigned channels, decays taken out of the doubles": big.removed.get(2, 0.0),
            "dissociation: assigned channels, decays taken out of the triples": big.removed.get(3, 0.0),
            "dissociation: sector excess doubles": doubles.value,
            "dissociation: sector excess doubles error": doubles.error,
            "dissociation: sector excess triples": triples.value,
            "dissociation: sector excess triples error": triples.error,
            "dissociation: acceptance (random tracks from peak crossings, mean)": acceptance.central,
            "dissociation: acceptance m/q range [Da]": f"{acceptance.mass_range[0]:.1f}-{acceptance.mass_range[1]:.1f}",
            "dissociation: PME whole sector excess taken out (upper estimate)": main.pme,
            "dissociation: PME whole sector excess taken out error": main.pme_err,
            "dissociation: sector, decays taken out of the doubles": main.removed.get(2, 0.0),
            "dissociation: sector, decays taken out of the triples": main.removed.get(3, 0.0),
            "dissociation: PME incl. events of four or more ions (model-dependent)": every.pme,
            "dissociation: PME incl. events of four or more ions error": every.pme_err,
            "dissociation: decays per multiplicity of four or more ions": (
                ", ".join(f"{label}: {decays:.0f}" for label, decays in large.items()) or "none counted"
            ),
            "dissociation: multiplicities not counted": (
                "; ".join(f"{c.label} ({c.reason})" for c in every.excluded) or "none"
            ),
            "dissociation: PME sector without acceptance correction and take-back": uncorrected.pme,
            "dissociation: share both heavier of the doubles' excess off the peaks": share,
            "dissociation: hint": self._hint(excess, results),
        } | {
            f"dissociation: excess {word} {_DIRECTION_NAMES[name]}": excess.value(name, k).value
            for k, word in enumerate(("doubles", "triples"))
            for name in DIRECTIONS
        })  # fmt: skip
        if main.corrected is not None:
            out["dissociation: corrected PME without the assigned decay channels"] = big.corrected
            out["dissociation: corrected PME without the assigned decay channels error"] = big.corrected_err
            out["dissociation: corrected PME whole sector excess taken out"] = main.corrected
            out["dissociation: corrected PME whole sector excess taken out error"] = main.corrected_err
            out["dissociation: corrected PME incl. events of four or more ions"] = every.corrected
            out["dissociation: detection efficiency"] = main.efficiency
        return out

    def _apply_theme(self, *_args) -> None:
        restyle_view(self._plot)
        text = "rgb({}, {}, {})".format(*theme_color("hint_text")[:3])
        self._negative_notice.setStyleSheet(f"QLabel {{ color: {text}; padding: {PADDING}px; }}")
        self._negative_background.set_colors(QColor(*theme_color("hint_background")[:3]))
        if self._last_result is not None:
            self._update_bar_chart(self._last_result, self._last_corrected)
            self._update_table(self._last_result, self._last_corrected)

    def set_dataset(self, dataset) -> None:
        if self._dataset is not None:
            self._dataset.peak_width.unsubscribe(self._on_peak_width_changed)
        self._dataset = dataset
        dataset.peak_width.subscribe(self._on_peak_width_changed)
        self._dissociation_seen_width = dataset.peak_width.manual
        self._clear_result()
        self._dissociation_tile.clear()
        self._dissociation_shown = None
        self._assigned_shown = None
        self._dissociation_cancelled_key = None
        if self._dissociation_running():
            # the previous dataset's: its results are not taken (`_from_current_worker`); start
            # again for this one once it has stopped
            self._dissociation_worker.request_cancel()
            self._dissociation_restart = True
        self._channel_labels = None
        self._dissociation_done_key = None
        self._show_dissociation_width()
        self._update_variant_combo()
        self._update_explanation()
        self._recompute()
        self._recompute_dissociation()
        self._split_panel.clear()
        self._split_shown_for = None
        self._recompute_split()

    def _clear_result(self) -> None:
        """Remove the distribution on display -- chart, table, PME tiles and what the efficiency
        correction added to them: nothing of another dataset, and nothing older under the banner of
        a failed computation (issue #137, `_shown_result`). The dissociation tile and "Events split
        across pulses" have computations of their own."""
        result_cleared(self)
        self._last_result = None
        self._last_corrected = None
        self._pme_tile.clear()
        self._corrected_pme_tile.clear()
        self._correction_error_banner.clear()
        self._negative_notice.setVisible(False)
        self._plot.clear()
        self._legend.clear()
        self._legend.setVisible(False)
        self._legend_boxes = []
        self._negative_markers = None
        self._cut_markers = None
        self._table.setRowCount(0)

    # --- section "Events split across pulses" ---------------------------------------------------

    def _on_split_expanded(self, expanded: bool) -> None:
        # Expanded, the section and the chart with the table each keep a minimum height, and
        # the view scrolls; it jumps to the section, so that one sees that something was added.
        self._content_scroll.set_section_expanded(expanded)
        if expanded:
            self._scroll_to_split_timer.start()
            self._recompute_split()
        else:
            self._scroll_to_split_timer.stop()

    def _recompute_split(self) -> None:
        """Start the diagnosis for the dataset and window in force, if the section is expanded, the
        view is shown and that result is not there yet. A running worker is left to finish;
        `_on_split_result` starts the next one if its result is no longer the one wanted."""
        if self._dataset is None or not self._split_panel.is_expanded():
            return
        if not self._shown_or_deferred("_recompute_split"):
            return
        wanted = (self._dataset, self._split_panel.window_ns())
        if self._split_shown_for == wanted:
            return
        if self._split_worker is not None and self._split_worker.isRunning():
            return
        self._split_panel.show_computing()
        self._split_worker = SplitEventsWorker(*wanted, self)
        self._split_worker.finished_result.connect(self._on_split_result)
        self._split_worker.failed.connect(self._on_split_failed)
        self._split_worker.start()

    def _on_split_result(self, payload: tuple) -> None:
        dataset, window_ns, result = payload
        if (dataset, window_ns) == (self._dataset, self._split_panel.window_ns()):
            self._split_shown_for = (dataset, window_ns)
            self._split_panel.show_result(result)
            result_shown(self._split_panel, dataset)  # the panel's plots are of this dataset (issue #137)
        else:  # the dataset or the window changed meanwhile
            self._recompute_split()

    def _on_split_failed(self, message: str) -> None:
        self._split_shown_for = None  # the panel shows no result any more (`show_error` clears it)
        self._split_panel.show_error(message)

    def _on_variant_changed(self) -> None:
        self._update_explanation()
        self._recompute()
        self._update_dissociation_controls()

    def refresh_species_selection(self) -> None:
        """Recompute after a species was (de)selected elsewhere (`species_selector_view.py`).

        `_recompute` already reads `self._dataset.effective_ranges` fresh
        each time (via the worker), so re-running it is all that's needed
        — no cached state here depends on which species are selected.
        The dissociation tile's acceptance range follows the channels of the selection.
        """
        self._recompute()
        self._recompute_dissociation()

    def _update_variant_combo(self) -> None:
        """The ranged variants need a range file: without one the field is disabled, and its
        tooltip says why (independent of the efficiency correction)."""
        has_ranges = self._dataset is not None and self._dataset.ranges is not None
        if self._dataset is not None and not has_ranges and self._current_variant() != "all":
            # Without ranges the worker computes all ions; show (and export) that, and keep the
            # remembered variant for the next dataset with ranges.
            with self._view_settings.muted():
                self._variant_combo.blockSignals(True)
                self._variant_combo.setCurrentIndex(self._variant_combo.findData("all"))
                self._variant_combo.blockSignals(False)
            self._update_explanation()
        self._variant_combo.setEnabled(has_ranges)
        self._variant_combo.setToolTip(_VARIANT_TOOLTIP if has_ranges else _VARIANT_TOOLTIP_NO_RANGES)

    def _current_variant(self) -> str:
        return self._variant_combo.currentData() or "all"

    def _update_explanation(self) -> None:
        _, summary, details = _VARIANTS[self._current_variant()]
        details = f"{details} {_ERRORS_EXPLANATION}"
        if self._correction_checkbox.isChecked():
            details = f"{details} {_DEAD_TIME_CAVEAT}\n\n{_CORRECTED_COUNTS_EXPLANATION}"
        if self._dissociation_checkbox.isChecked():
            details = f"{details}\n\n{_DISSOCIATION_CAPTION}: {_DISSOCIATION_TOOLTIP}"
        self._explanation_label.set_text(summary, details)

    def _set_correction_controls_enabled(self, enabled: bool) -> None:
        self._efficiency_spin.setEnabled(enabled)
        self._efficiency_err_spin.setEnabled(enabled)
        self._n_max_spin.setEnabled(enabled)
        self._reliable_spin.setEnabled(enabled)

    def _on_correction_toggled(self, checked: bool) -> None:
        self._set_correction_controls_enabled(checked)
        self._update_explanation()
        self._update_correction()

    def _update_n_max_bounds(self, result: MultiplicityStatistics) -> None:
        """Keep the n_max spin box's floor at the largest *observed* multiplicity.

        `correct_multiplicity_for_efficiency` rejects an `n_max` smaller
        than that (see its docstring) — `setMinimum` enforces the same
        floor here and clamps/raises the current value if the new dataset
        or variant has a smaller range than before, while otherwise
        leaving a larger value the user chose deliberately untouched.
        """
        largest_observed = int(result.multiplicities.max()) if result.multiplicities.size else 1
        self._n_max_spin.setMinimum(largest_observed)

    def _recompute(self) -> None:
        if self._dataset is None or not self._shown_or_deferred("_recompute"):
            return
        if self._worker is not None and self._worker.isRunning():
            return

        self._error_banner.clear()
        self._update_variant_combo()
        self._worker = MultiplicityWorker(self._dataset, self._current_variant(), self)
        self._worker.finished_result.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_result(self, result: MultiplicityStatistics) -> None:
        result_shown(self)
        self._last_result = result
        self._update_n_max_bounds(result)
        self._update_table(result, None)
        self._pme_tile.set_value(
            format_value_with_error(result.pme * 100, result.pme_err * 100, "%"),
            "fraction of ions in multiple events",
        )
        self._update_correction()

    def _on_failed(self, message: str) -> None:
        self._clear_result()
        self._error_banner.show_error("Failed to compute multiplicity statistics", message)

    def _update_correction(self) -> None:
        """Recompute the efficiency correction (if enabled) and redraw, entirely on the GUI thread.

        Unlike `_recompute`, this never touches the dataset or spawns a
        `MultiplicityWorker`: `correct_multiplicity_for_efficiency` is a
        tiny dense linear solve over at most a few dozen multiplicities
        (see its docstring — the response matrix is `n_max` x `n_max`),
        well under the "fraction of a second" threshold above which a computation
        needs a `QThread`. Toggling the
        checkbox or nudging a spin box therefore updates instantly, without
        re-reading the dataset the way changing `_variant_combo` does.
        """
        if self._last_result is None:
            return

        self._correction_error_banner.clear()
        self._negative_notice.setVisible(False)
        self._corrected_pme_tile.setToolTip(_CORRECTED_PME_TOOLTIP)
        if not self._correction_checkbox.isChecked():
            self._last_corrected = None
            self._corrected_pme_tile.clear()
            self._update_bar_chart(self._last_result, None)
            self._update_table(self._last_result, None)
            self._recompute_dissociation()
            return

        efficiency = self._efficiency_spin.value()
        efficiency_err = self._efficiency_err_spin.value()
        n_max = self._n_max_spin.value()
        try:
            corrected = correct_multiplicity_for_efficiency(
                self._last_result, efficiency, efficiency_err, n_max
            )
        except ValueError as exc:
            self._last_corrected = None
            self._corrected_pme_tile.clear()
            self._correction_error_banner.show_error(
                "Cannot correct multiplicity distribution", str(exc)
            )
            self._update_bar_chart(self._last_result, None)
            self._update_table(self._last_result, None)
            return

        self._last_corrected = corrected
        self._corrected_pme_tile.setToolTip(
            f"{_CORRECTED_PME_TOOLTIP}\n\nHere: ± {corrected.pme_err * 100:.3g} % in total = "
            f"± {corrected.pme_err_efficiency * 100:.3g} % from ε and "
            f"± {corrected.pme_err_statistical * 100:.3g} % statistical, added in quadrature."
        )
        # The efficiency used is recorded on the tile (CONTRIBUTING.md, "Code conventions").
        self._corrected_pme_tile.set_value(
            format_value_with_error(corrected.pme * 100, corrected.pme_err * 100, "%"),
            f"ε = {efficiency:.2f} ± {efficiency_err:.2f}, n_max = {n_max}",
        )
        self._update_bar_chart(self._last_result, corrected)
        self._update_table(self._last_result, corrected)
        self._update_negative_notice(corrected)
        self._recompute_dissociation()

    def _update_negative_notice(self, corrected: EfficiencyCorrectedMultiplicity) -> None:
        """Name the negative corrected counts that say the distribution does not fit the model:
        those more than `_NEGATIVE_NOTICE_SIGMAS` errors below zero, and any at a multiplicity
        marked as reliable. Other negative counts stay marked in the table and the chart only."""
        limit = self._reliable_spin.value()
        named = [
            int(m)
            for m, count, error in zip(corrected.multiplicities, corrected.event_counts, corrected.event_counts_err)
            if count < 0 and (m <= limit or -count > _NEGATIVE_NOTICE_SIGMAS * error)
        ]
        if not named:
            return
        names = ", ".join(str(m) for m in named)
        self._negative_notice.setText(
            f"Negative corrected event count at m = {names}: more than {_NEGATIVE_NOTICE_SIGMAS:g} "
            "statistical errors below zero, or at a multiplicity marked as reliable. No event count "
            "can be negative; the observed distribution does not fit the model of independent "
            "losses (a step or a limit at its upper end). See the table for each count and its "
            "error. The corrected PME is affected far less than the single counts (see its tooltip)."
        )
        self._negative_notice.setVisible(True)

    def _update_bar_chart(
        self,
        result: MultiplicityStatistics,
        corrected: EfficiencyCorrectedMultiplicity | None,
    ) -> None:
        """Draw the observed ion-count bars, plus the corrected ones alongside them if `corrected` is given.

        Observed bars stay filled (as before correction support existed);
        corrected bars are drawn outline-only in `neutral_curve` (the color
        this app already uses for a secondary/reference series, e.g.
        `mass_spectrum_view`'s reference curve) so the two are visually
        distinct without needing a new theme color. `corrected.event_counts`
        is a *true event* count per true multiplicity — multiplied by that
        multiplicity here to get the ion count comparable to `result.ion_counts`.

        Corrected bars above "Reliable up to m" are dashed and fainter. A negative corrected
        count has no bar (the view does not go below zero); a triangle on the axis marks its
        place. The error bars are the statistical errors of the corrected counts, times m.

        The y axis is framed for the observed bars and the reliable corrected ones. A not
        reliable bar taller than that is drawn up to the top of the frame only, without error
        bar, and a triangle there says so; hovering it (or the triangle of a negative count)
        shows the value.
        """
        self._plot.clear()
        self._legend.clear()
        self._legend.setVisible(False)
        self._legend_boxes = []
        self._negative_markers = None
        self._cut_markers = None
        corrected_bar_items: list[pg.BarGraphItem] = []
        dashed_bar_items: list[pg.BarGraphItem] = []
        x = np.asarray(result.multiplicities, dtype=float)
        max_x = float(x.max()) if x.size else 0.0
        max_y = float(np.max(result.ion_counts + result.ion_counts_err)) if result.ion_counts.size else 1.0

        width = 0.6 if corrected is None else 0.35
        offset = 0.0 if corrected is None else -0.175
        bars = pg.BarGraphItem(x=x + offset, height=result.ion_counts, width=width, brush=theme_color("accent"))
        # The data export (issue #56): at the multiplicity, not beside it.
        annotate_export(bars, name="observed", x=x)
        self._plot.addItem(bars)
        self._legend_boxes += [
            (a - 0.175, a + 0.175, t) for a, t in zip(x + offset, result.ion_counts + result.ion_counts_err, strict=True)
        ]
        errors = pg.ErrorBarItem(
            x=x + offset,
            y=result.ion_counts,
            top=result.ion_counts_err,
            bottom=result.ion_counts_err,
            beam=0.2,
        )
        self._plot.addItem(errors)

        if corrected is not None:
            corrected_x = np.asarray(corrected.multiplicities, dtype=float)
            corrected_ion_counts = corrected_x * np.asarray(corrected.event_counts, dtype=float)
            corrected_ion_errors = corrected_x * np.asarray(corrected.event_counts_err, dtype=float)
            reliable = corrected_x <= self._reliable_spin.value()
            negative = corrected_ion_counts < 0
            if (reliable & ~negative).any():
                framed = (corrected_ion_counts + corrected_ion_errors)[reliable & ~negative]
                max_y = max(max_y, float(np.max(framed)))
            top = max_y * _Y_HEADROOM
            cut = ~reliable & (corrected_ion_counts > top)
            color = theme_color("neutral_curve")
            faint = (*color[:3], 130)
            dashed = pg.mkPen(faint, width=1.5, style=Qt.PenStyle.DashLine)
            for shown, pen, with_errors in (
                (reliable & ~negative, pg.mkPen(color, width=2), True),
                (~reliable & ~negative & ~cut, dashed, True),
                (cut, dashed, False),
            ):
                if not shown.any():
                    continue
                heights = np.minimum(corrected_ion_counts[shown], top)
                corrected_bars = pg.BarGraphItem(x=corrected_x[shown] + 0.175, height=heights, width=0.35, brush=None, pen=pen)
                # The data export: at the multiplicity, the true count (not cut at the top), and
                # whether the bar is drawn as reliable.
                annotate_export(
                    corrected_bars, name="corrected", x=corrected_x[shown], y=corrected_ion_counts[shown],
                    columns={"reliable": reliable[shown]},
                )  # fmt: skip
                self._plot.addItem(corrected_bars)
                (corrected_bar_items if pen is not dashed else dashed_bar_items).append(corrected_bars)
                self._legend_boxes += [
                    (a - 0.175, a + 0.175, t + (e if with_errors else 0.0))
                    for a, t, e in zip(corrected_x[shown] + 0.175, heights, corrected_ion_errors[shown], strict=True)
                ]
                if with_errors:
                    self._plot.addItem(
                        pg.ErrorBarItem(
                            x=corrected_x[shown] + 0.175,
                            y=heights,
                            top=corrected_ion_errors[shown],
                            bottom=corrected_ion_errors[shown],
                            beam=0.2,
                            pen=pen,
                        )
                    )

            def values(selected: np.ndarray, note: str) -> list[str]:
                return [
                    f"m = {m:.0f}: {format_number(count, 0, grouped=True)} ± {format_number(error, 0, grouped=True)} ions in corrected events ({note})"
                    for m, count, error in zip(
                        corrected_x[selected], corrected_ion_counts[selected], corrected_ion_errors[selected]
                    )
                ]

            marker_style = {
                "size": 14,
                "brush": pg.mkBrush(theme_color("hint_background")),
                "pen": pg.mkPen(theme_color("hint_text"), width=1.5),
                "hoverable": True,
                "tip": lambda x, y, data: data,
            }
            if negative.any():
                self._negative_markers = pg.ScatterPlotItem(
                    x=corrected_x[negative] + 0.175,
                    y=np.zeros(int(negative.sum())),
                    symbol="t",
                    data=values(negative, "negative, no bar"),
                    **marker_style,
                )
                # Exported as the values they stand for (a negative count has no bar).
                annotate_export(
                    self._negative_markers, name="corrected", x=corrected_x[negative], y=corrected_ion_counts[negative],
                    columns={"reliable": reliable[negative]},
                )  # fmt: skip
                limit_export_marker_width(self._negative_markers, 0.35)  # the width of the bars beside it
                self._plot.addItem(self._negative_markers)
            if cut.any():
                # Inside the headroom, so that the triangle is not cut by the edge of the view.
                self._cut_markers = pg.ScatterPlotItem(
                    x=corrected_x[cut] + 0.175,
                    y=np.full(int(cut.sum()), max_y * (1 + _Y_HEADROOM) / 2),
                    symbol="t1",
                    data=values(cut, "not reliable; the bar is cut off at the top of the chart"),
                    **marker_style,
                )
                annotate_export(self._cut_markers, exclude=True)  # its bar is exported, at its true count
                limit_export_marker_width(self._cut_markers, 0.35)
                self._plot.addItem(self._cut_markers)
            if corrected_x.size:
                max_x = max(max_x, float(corrected_x.max()))
            self._fill_legend(bars, corrected_bar_items, dashed_bar_items, corrected, color)

        self._position_view(max_x, max_y)
        self._fit_legend()

    def _fill_legend(self, bars, corrected_bar_items, dashed_bar_items, corrected, color) -> None:
        """The entries of the legend: the observed bars, the corrected values with the detection
        efficiency used, and, each only if the result has one, the dashed bars of not reliable
        counts, the triangle of a negative corrected count and the triangle of a bar cut off at the top."""
        legend = self._legend
        legend.setLabelTextColor(theme_color("foreground"))
        if not corrected_bar_items:  # every corrected count is negative: the symbol of a bar all the same
            corrected_bar_items = [
                pg.BarGraphItem(x=[0.0], height=[0.0], width=0.35, brush=None, pen=pg.mkPen(color, width=2))
            ]
        legend.addItem(bars, "Observed")
        legend.addItem(corrected_bar_items[0], f"Corrected (detection efficiency ε = {corrected.efficiency:.2f})")
        if dashed_bar_items:
            legend.addItem(dashed_bar_items[0], f"Not reliable (above m = {self._reliable_spin.value()})")
        if self._negative_markers is not None:
            legend.addItem(self._negative_markers, "Negative corrected count")
        if self._cut_markers is not None:
            legend.addItem(self._cut_markers, "Not reliable, bar cut off at the top")
        legend.setVisible(True)

    def legend_entries(self) -> list[str]:
        """The names the legend lists, top to bottom; none while it is not shown (for tests and scripts)."""
        if not self._legend.isVisible():
            return []
        return [label.text.replace("<br>", " ") for _sample, label in self._legend.items]

    def _on_view_box_resized(self) -> None:
        """Keep the legend clear of the data when the plot changes size. An export lays the plot out
        at a size of its own and calls `_fit_legend` itself, with the fonts of the export set."""
        plot, widget = self._plot.getPlotItem().geometry(), self._plot.viewport()
        if abs(plot.width() - widget.width()) > 1 or abs(plot.height() - widget.height()) > 1:
            return  # not laid out in the widget: an export (issue #83)
        self._fit_legend()

    def _save_legend_layout(self):
        """For an export, which wraps the legend for its own size: gives the screen its own again."""
        return self._fit_legend

    def _export_warning(self) -> str:
        return _LEGEND_MISFIT if self._legend_misfit and self._legend.isVisible() else ""

    def _compact_legend(self, compact: bool) -> None:
        layout = self._legend.layout
        layout.setContentsMargins(*([_LEGEND_COMPACT_MARGIN] * 4 if compact else self._legend_margins))
        layout.setVerticalSpacing(_LEGEND_COMPACT_ROW_SPACING if compact else self._legend_row_spacing)
        self._legend_compact = compact
        self._size_legend()

    def _size_legend(self) -> None:
        legend = self._legend
        legend.layout.activate()
        # `updateSize` adds up the entries' current sizes, which the layout may have stretched: back
        # to their own first (as `meta_analysis_view._measured_legend` does)
        for _sample, label in legend.items:
            label.resize(label.effectiveSizeHint(Qt.SizeHint.PreferredSize))
        legend.updateSize()
        if self._legend_compact:  # `updateSize` does not know of the tighter rows
            height = legend.layout.effectiveSizeHint(Qt.SizeHint.PreferredSize).height()
            legend.setGeometry(0, 0, legend.geometry().width(), height)
        legend.layout.activate()

    def _wrap_legend(self, available: float) -> None:
        """Wrap the entries so that the legend is at most `available` wide, where one line per entry
        would be wider (issue #132); else one line each."""
        legend = self._legend
        labels = [label for _sample, label in legend.items]
        for label in labels:
            if "<br>" in label.text:
                label.setText(label.text.replace("<br>", " "))
        self._size_legend()
        width = legend.geometry().width()
        if width > available:
            # what the legend adds beside the widest text: symbol, spacing, margins
            room = available - (width - max(label.itemRect().width() for label in labels))
            for label in labels:
                if label.itemRect().width() <= room:
                    continue
                lines: list[str] = []
                for word in _LEGEND_BREAK.split(label.text):
                    if lines:
                        label.setText(f"{lines[-1]} {word}")
                        if label.itemRect().width() <= room:
                            lines[-1] = f"{lines[-1]} {word}"
                            continue
                    lines.append(word)
                label.setText("<br>".join(lines))
            self._size_legend()

    def _arrange_legend(self, width: float, height: float) -> bool:
        """The legend for a plot area of `width` x `height`: wrapped where too wide, set tighter where
        too high. Returns whether it changed."""

        def state():
            return self._legend_compact, [label.text for _sample, label in self._legend.items]

        before = state()
        for compact in (False, True):
            self._compact_legend(compact)
            self._wrap_legend(width - 2 * _LEGEND_MARGIN)
            if self._legend.geometry().height() + _LEGEND_MARGIN + _LEGEND_GAP <= _LEGEND_MAX_FRACTION * height:
                break
        return state() != before

    def _fit_legend(self) -> bool:
        """Wrap the legend where it is wider than the plot area (`_arrange_legend`) and raise the top of the y range, if need be, so that the legend stands clear of the data.

        The legend is anchored top right and takes `legend height + margin + gap` from the top of
        the plot area, whatever the size of the plot or the font of an export. The bars and error
        bars that reach under it (those that end right of its left edge) must stay below it: the y
        range is made as tall as needed for the tallest of them to be, measured in the plot's own
        units (pixels, points in an export), and never lower than the frame of `_position_view`.
        Most datasets need nothing (the distribution falls to the right). A plot the user zoomed
        or panned keeps its range. A legend that is too large even when wrapped is noted for the
        export (`_export_warning`). Returns whether a text or the range was changed."""
        legend, view_box = self._legend, self._plot.getViewBox()
        self._legend_misfit = False
        if not legend.isVisible() or not self._legend_boxes or self._framed is None:
            return False
        width, height = view_box.width(), view_box.height()
        if width < 40 or height < 40:
            return False  # not laid out yet
        arranged = self._arrange_legend(width, height)
        legend.setOffset((-_LEGEND_MARGIN, _LEGEND_MARGIN))  # anchor it again at its size now
        size = legend.geometry().size()  # not `legend.size`: pyqtgraph keeps its fixed-size option there
        reserved = (size.height() + _LEGEND_MARGIN + _LEGEND_GAP) / height
        self._legend_misfit = size.width() > width - _LEGEND_MARGIN or reserved > 1.0
        (x_lo, x_hi), (y_lo, y_hi) = view_box.viewRange()
        framed_x, framed_y = self._framed
        if not (
            math.isclose(x_lo, 0.0, abs_tol=1e-9)
            and math.isclose(x_hi, framed_x, rel_tol=1e-9)
            and math.isclose(y_lo, 0.0, abs_tol=1e-9)
            and any(math.isclose(y_hi, known, rel_tol=1e-9) for known in self._framed_y)
        ):
            return arranged
        left = x_lo + (width - _LEGEND_MARGIN - size.width()) / width * (x_hi - x_lo)
        under = [top for _a, b, top in self._legend_boxes if b > left]
        self._legend_misfit = self._legend_misfit or bool(under) and reserved > _LEGEND_MAX_FRACTION
        wanted = framed_y
        if under:
            wanted = max(framed_y, max(under) / (1.0 - min(reserved, _LEGEND_MAX_FRACTION)))
        if math.isclose(wanted, y_hi, rel_tol=1e-9):
            return arranged
        view_box.setRange(yRange=(0.0, wanted), padding=0)
        self._framed_y.append(wanted)
        return True

    def _position_view(self, max_x: float, max_y: float) -> None:
        """Frame the bar chart and cap its pan/zoom range to non-negative multiplicity and ion count.

        Neither a negative multiplicity nor a negative ion count is
        physically meaningful, so `ViewBox.setLimits(xMin=0, yMin=0)` keeps
        the view from ever being panned or zoomed past either axis's
        origin. `setRange` before `setLimits`, not after: this view has no
        locked aspect ratio, so it doesn't hit the specific stale-tick-label
        quirk `setLimits`-after-`setRange` causes on one that does (see
        "Code conventions" in CONTRIBUTING.md, and `saxey_view.py`'s
        `_position_image`) — but the ordering is free insurance against it,
        so it's followed here too.

        `max_x`/`max_y` are the largest multiplicity and (ion count + its
        error bar) to fit, already combining the observed series with the
        reliable part of the corrected one, if shown — see `_update_bar_chart`.
        """
        view_box = self._plot.getViewBox()
        x_hi = max_x + 1.0 if max_x else 1.0
        y_hi = max_y * _Y_HEADROOM if max_y else 1.0
        view_box.setRange(xRange=(0.0, x_hi), yRange=(0.0, y_hi), padding=0)
        view_box.setLimits(xMin=0, yMin=0)
        self._framed = (x_hi, y_hi)
        self._framed_y = [y_hi]

    def _update_table(
        self, result: MultiplicityStatistics, corrected: EfficiencyCorrectedMultiplicity | None
    ) -> None:
        """Fill the table: the observed counts, and with `corrected` a sixth column with the
        corrected event counts and their errors, one row per multiplicity 1..n_max.

        A corrected count above "Reliable up to m" is gray and in parentheses, a negative one
        highlighted; either says why in its tooltip.
        """
        headers = [*_TABLE_HEADERS, _CORRECTED_HEADER] if corrected is not None else _TABLE_HEADERS
        self._table.setColumnCount(len(headers))
        self._table.setHorizontalHeaderLabels([label for label, _ in headers])
        for col, (_, tooltip) in enumerate(headers):
            self._table.horizontalHeaderItem(col).setToolTip(tooltip)

        observed_row = {int(mult): row for row, mult in enumerate(result.multiplicities)}
        multiplicities = [int(m) for m in (result.multiplicities if corrected is None else corrected.multiplicities)]
        self._table.setRowCount(len(multiplicities))
        for table_row, mult in enumerate(multiplicities):
            row = observed_row.get(mult)
            if row is None:  # n_max above the largest observed multiplicity: nothing was observed
                values = [str(mult), "–", "–", "–", "–"]
            else:
                values = [
                    str(mult),
                    f"{format_number(result.ion_counts[row], grouped=False)} ± {format_number(result.ion_counts_err[row], 0, grouped=False)}",
                    _format_fraction(result.ion_fraction[row]),
                    f"{format_number(result.event_counts[row], grouped=False)} ± {format_number(result.event_counts_err[row], 0, grouped=False)}",
                    _format_fraction(result.event_fraction[row]),
                ]
            for col, value in enumerate(values):
                self._table.setItem(table_row, col, QTableWidgetItem(value))
            if corrected is not None:
                self._table.setItem(table_row, len(values), self._corrected_item(corrected, mult))
        self._table.resizeColumnsToContents()
        # Every column stays visible: the pane never gets narrower than the columns need, also
        # not through a restored or dragged splitter position (no horizontal scroll bar).
        table = self._table
        needed = (
            sum(table.columnWidth(i) for i in range(table.columnCount()))
            + 2 * table.frameWidth()
            + table.verticalScrollBar().sizeHint().width()
        )
        self._table_pane.setMinimumWidth(needed)

    def _corrected_item(self, corrected: EfficiencyCorrectedMultiplicity, mult: int) -> QTableWidgetItem:
        """The table cell of one corrected event count, marked if it is negative or not reliable."""
        count = float(corrected.event_counts[mult - 1])
        error = float(corrected.event_counts_err[mult - 1])
        text = f"{format_number(count, 0, grouped=False)} ± {format_number(error, 0, grouped=False)}"
        tooltips = [_CORRECTED_CELL_TOOLTIP]
        limit = self._reliable_spin.value()
        unreliable = mult > limit
        if unreliable:
            text = f"({text})"
            tooltips.append(_UNRELIABLE_CELL_TOOLTIP.format(limit=limit))
        item = QTableWidgetItem(text)
        if unreliable:
            item.setForeground(QBrush(self.palette().color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text)))
        if count < 0:
            sigmas = -count / error if error > 0 else float("inf")
            tooltips.append(_NEGATIVE_CELL_TOOLTIP.format(sigmas=sigmas))
            item.setBackground(QBrush(QColor(*theme_color("hint_background")[:3])))
            item.setForeground(QBrush(QColor(*theme_color("hint_text")[:3])))
        item.setToolTip("\n\n".join(tooltips))
        return item

    # --- tile "PME without in-flight dissociation" (issue #26, part 4) ------------------------------

    def _update_dissociation_controls(self) -> None:
        """Checkbox and width field enabled for "All ions" with a range file; the tile shown while
        checked, grayed with the reason in the ranged variants."""
        has_ranges = self._dataset is not None and self._dataset.ranges is not None
        all_ions = self._current_variant() == "all"
        checked = self._dissociation_checkbox.isChecked()
        self._dissociation_checkbox.setEnabled(has_ranges or self._dataset is None)
        self._dissociation_width_spin.setEnabled(checked and has_ranges)
        self._show_dissociation_width()  # also enables "Auto"
        self._dissociation_tile.setVisible(checked)
        self._dissociation_tile.setEnabled(all_ions and has_ranges)
        if checked and not all_ions:
            self._dissociation_tile.setToolTip(
                "Only for the variant \"All ions\": in the ranged variants the fragments of a decay lie "
                "outside the ranges and are counted otherwise.\n\n" + _DISSOCIATION_TOOLTIP
            )
        elif checked and not has_ranges:
            self._dissociation_tile.setToolTip("Needs a range file: the peak lines and nodes come from it.")
        self._recompute_dissociation()

    def _on_dissociation_toggled(self, checked: bool) -> None:
        if not checked and self._dissociation_running():
            self._dissociation_restart = False
            self._dissociation_worker.request_cancel()  # not wanted any more
        self._dissociation_cancelled_key = None
        self._update_explanation()
        self._update_dissociation_controls()

    def _on_dissociation_width_edited(self, value: float) -> None:
        # the lowest step reads "auto": back to the estimate
        self.set_dissociation_width(None if value <= self._dissociation_width_spin.minimum() else value * 1e-3)

    def _on_dissociation_auto(self) -> None:
        self.set_dissociation_width(None)

    def _dissociation_manual_width(self) -> float | None:
        return self._dataset.peak_width.manual if self._dataset is not None else None

    def _dissociation_used_width(self) -> float | None:
        return self._dataset.peak_width.value() if self._dataset is not None else None

    def set_dissociation_width(self, rel_fwhm: float | None) -> None:
        """Enter FWHM/m (None: back to the estimate), as the field and "Auto" do. It is the
        dataset's: "Decay channels" in the Saxey view shows the change too. Without a dataset
        there is nothing to set."""
        if self._dataset is not None:
            self._dataset.peak_width.set_manual(rel_fwhm)

    def _on_peak_width_changed(self) -> None:
        """The dataset's FWHM/m changed, here or in "Decay channels": show it, and compute again
        (now, or at the next showing) if the entered value is another one."""
        self._show_dissociation_width()
        manual = self._dissociation_manual_width()
        if manual != self._dissociation_seen_width:
            self._dissociation_seen_width = manual
            self._recompute_dissociation()

    def _show_dissociation_width(self) -> None:
        """The field shows the dataset's FWHM/m: entered, else the estimate, else "auto"."""
        setting = self._dataset.peak_width if self._dataset is not None else None
        value = setting.value() if setting is not None else None
        self._dissociation_width_spin.blockSignals(True)
        if value is not None:
            self._dissociation_width_spin.setValue(value * 1e3)
        else:
            self._dissociation_width_spin.setValue(self._dissociation_width_spin.minimum())
        self._dissociation_width_spin.blockSignals(False)
        manual = setting is not None and setting.manual is not None
        self._dissociation_auto_button.setEnabled(manual and self._dissociation_width_spin.isEnabled())

    def _dissociation_key(self) -> tuple:
        return ("dissociation_bound", self._dissociation_manual_width(), species_assignment_key(self._dataset.effective_ranges))

    def _dissociation_efficiency(self) -> tuple | None:
        if not self._correction_checkbox.isChecked():
            return None
        return (self._efficiency_spin.value(), self._efficiency_err_spin.value(), self._n_max_spin.value())

    def _decay_channels_in_use(self) -> tuple:
        """The decay channels of the ranges in use (as "Decay channels" counts them), kept per
        species assignment."""
        ranges = self._dataset.effective_ranges
        species = species_assignment_key(ranges)
        if self._channel_labels is None or self._channel_labels[0] != species:
            channels = decay_channels(ranges).channels if ranges is not None else ()
            self._channel_labels = (species, channels)
        return self._channel_labels[1]

    def _assigned_source(self) -> tuple:
        """What the large number is computed from: `("none",)` without a decay channel in the ranges
        in use, `(decay key, assigned channel numbers)` when "Decay channels" has a result at this
        tile's FWHM/m (part of the tile's key, so a new rating counts), else `("count", decay key)`:
        the tile's worker counts the channels itself (follow-up decision 3)."""
        channels = self._decay_channels_in_use()
        if not channels:
            return ("none",)
        key = decay_result_key(self._dataset, self._dissociation_manual_width(), channels)
        decay = self._dataset.results.get(key)
        if decay is None:
            return ("count", key)
        return (key, assigned_channels(decay))

    def _dissociation_request_key(self) -> tuple:
        """(sector key, efficiency, assigned-channel source): everything the tile shows depends on."""
        return (self._dissociation_key(), self._dissociation_efficiency(), self._assigned_source())

    def refresh_assigned_channels(self) -> None:
        """A result of "Decay channels" arrived (the Saxey view's `decay_result_ready`): bring the
        tile's large number up to date -- now if it is shown, else at its next showing; a
        computation of the tile running meanwhile is followed by one with it."""
        self._recompute_dissociation()

    def _dissociation_running(self) -> bool:
        return self._dissociation_worker is not None and self._dissociation_worker.isRunning()

    def _update_cancel_button(self) -> None:
        """"Cancel" while the tile computes, "Compute" after a cancel, hidden otherwise."""
        button = self._dissociation_cancel_button
        if self._dissociation_running() and not self._dissociation_worker.cancel_event.is_set():
            button.setText("Cancel")
            button.setVisible(self._dissociation_checkbox.isChecked())
        elif self._dissociation_cancelled_key is not None:
            button.setText("Compute")
            button.setVisible(self._dissociation_checkbox.isChecked())
        else:
            button.setVisible(False)

    def _on_dissociation_cancel_clicked(self) -> None:
        if self._dissociation_running() and not self._dissociation_worker.cancel_event.is_set():
            self._dissociation_cancelled_key = self._dissociation_worker_key
            self._dissociation_restart = False
            self._dissociation_worker.request_cancel()
            self._update_cancel_button()
        else:
            self._dissociation_cancelled_key = None
            self._recompute_dissociation()

    def _recompute_dissociation(self) -> None:
        """Start the tile's computation for the settings in force, if it is wanted and shown, and not
        cancelled for these settings."""
        if (
            self._dataset is None
            or self._dataset.ranges is None
            or not self._dissociation_checkbox.isChecked()
            or self._current_variant() != "all"
        ):
            self._update_cancel_button()
            return
        if not self._shown_or_deferred("_recompute_dissociation"):
            return
        key = self._dissociation_request_key()
        if key == self._dissociation_done_key:
            return
        if self._dissociation_running():
            if self._dissociation_worker_key != key:
                self._dissociation_restart = True
                if self._dissociation_worker_key[0] != key[0]:
                    self._dissociation_worker.request_cancel()  # the sector itself changed
            return
        if key == self._dissociation_cancelled_key:
            self._update_cancel_button()
            return
        self._dissociation_cancelled_key = None
        results = self._dataset.results
        estimate = self._dataset.peak_width.estimate
        self._show_dissociation_width()
        self._dissociation_tile.set_value("…", SECTOR_STATUS)
        self._dissociation_worker_key = key
        self._dissociation_restart = False
        source = key[2]
        decay = (results.get(source[0]), source[1]) if len(source) == 2 and source[0] != "count" else None
        count = self._decay_channels_in_use() if source[0] == "count" else None
        self._dissociation_worker = DissociationWorker(
            self._dataset, shared_pairs(self._dataset), self._dissociation_manual_width(), estimate,
            results.get(self._dissociation_key()), self._dissociation_efficiency(), key, decay, count, self,
        )  # fmt: skip
        self._dissociation_worker.sector_ready.connect(self._on_dissociation_sector)
        self._dissociation_worker.counting_elsewhere.connect(self._on_counting_elsewhere)
        self._dissociation_worker.finished_result.connect(self._on_dissociation_result)
        self._dissociation_worker.failed.connect(self._on_dissociation_failed)
        self._dissociation_worker.cancelled.connect(self._on_dissociation_cancelled)
        self._dissociation_worker.finished.connect(self._on_dissociation_finished)
        self._dissociation_worker.start()
        self._update_cancel_button()

    def _from_current_worker(self) -> bool:
        """Whether the signal comes from the worker of the dataset on display (a worker of the
        previous dataset can still report after `set_dataset`)."""
        worker = self.sender()
        return worker is self._dissociation_worker and worker._dataset is self._dataset

    def _on_dissociation_sector(self, payload: tuple) -> None:
        """The sector is done, the decay channels are being counted: keep the sector and show its
        value and the hint below the status."""
        if self._dataset is None or not self._from_current_worker():
            return
        key, estimate, excess, acceptance, results = payload
        self._dataset.peak_width.set_estimate(estimate)
        self._dataset.results.put(key[0], _CachedSector(excess, acceptance))
        hint = self._hint(excess, results)
        self._counting_lines = [self._sector_line(results[0]), *([hint] if hint else [])]
        self._dissociation_tile.set_value("…", "\n".join([COUNTING_STATUS, *self._counting_lines]))

    def _on_counting_elsewhere(self, origin: str) -> None:
        """The channels are being counted for another view already: say where; the tile waits for
        that result instead of counting a second time (issue #94)."""
        if self._dataset is None or not self._from_current_worker():
            return
        self._dissociation_tile.set_value("…", "\n".join([counting_elsewhere_status(origin), *self._counting_lines]))

    def _on_dissociation_result(self, payload: tuple) -> None:
        key, estimate, excess, acceptance, results, counted, assigned = payload
        if self._dataset is None or not self._from_current_worker():
            return
        # shown here and in "Decay channels"; a new estimate only redraws, it computes nothing
        self._dataset.peak_width.set_estimate(estimate)
        if excess is not None:
            self._dataset.results.put(key[0], _CachedSector(excess, acceptance))
        if counted is not None:  # "Decay channels" counted here: stored for the Saxey view too
            decay_key = key[2][1]
            self._dataset.results.put(decay_key, counted)
            key = (key[0], key[1], (decay_key, assigned_channels(counted)))
            self.decay_result_ready.emit()
        if key == self._dissociation_request_key():
            self._dissociation_done_key = key
            if results is None:
                self._dissociation_tile.set_value("–", "no single-isotope peak to estimate FWHM/m from: enter it")
            else:
                self._dissociation_shown = (key, excess, acceptance, results)
                source = key[2]
                self._assigned_shown = (source[1], assigned) if len(source) == 2 else None
                self._show_dissociation(excess, acceptance, results)

    def _large_value(self):
        """(the large number's `PmeWithoutDissociation`, the line under it): the assigned channels
        taken out; nothing taken out without a decay channel or without one rated track-like."""
        observed = self._dissociation_shown[3][3]
        if self._assigned_shown is None:
            return observed, NO_CHANNEL_LINE
        numbers, assigned = self._assigned_shown
        return assigned, (ASSIGNED_LINE if numbers else NONE_TRACK_LIKE_LINE)

    @staticmethod
    def _hint(excess, results) -> str:
        """The tile's hint line (follow-up decision 4): none unless taking out the whole sector
        moves the PME by more than `HINT_SIGMAS` statistical errors; then "shared delays" if "both
        heavier" is more than `DELAY_SHARE` of the doubles' excess off the peaks, else "may include
        correlated pairs"."""
        main, observed = results[0], results[3]
        if not main.pme_err > 0 or (observed.pme - main.pme) <= HINT_SIGMAS * main.pme_err:
            return ""
        share = excess.share("both up", 0)
        return HINT_DELAYS if share is not None and share > DELAY_SHARE else HINT_CORRELATED

    @staticmethod
    def _sector_line(main) -> str:
        line = f"{SECTOR_LINE}: {main.pme * 100:.2f} %"
        if main.corrected is not None:
            line += f", corrected {main.corrected * 100:.2f} %"
        return line

    def _assigned_tip(self, big) -> str:
        """The tooltip's sentence on the large number's channels."""
        if self._assigned_shown is None:
            return "Here: no decay channel in the range file, nothing taken out (the observed PME)."
        numbers = self._assigned_shown[0]
        if not numbers:
            return f"Here: no channel rated track-like in \"{DECAY_CHANNELS_TITLE}\", nothing taken out (the observed PME)."
        tip = (
            f"Here channels {', '.join(map(str, numbers))}: taken out {big.removed[2]:.0f} \u00b1 "
            f"{big.removed_err[2]:.0f} doubles and {big.removed[3]:.0f} \u00b1 "
            f"{big.removed_err[3]:.0f} triples (acceptance-corrected channel sums), PME "
            f"{big.pme * 100:.3f} \u00b1 {big.pme_err * 100:.3f} %"
        )
        if big.corrected is not None:
            tip += f", corrected for \u03b5 = {big.efficiency:.2f}: " + format_value_with_error(
                big.corrected * 100, big.corrected_err * 100, "%"
            )
        return tip + "."

    def _show_dissociation(self, excess, acceptance, results) -> None:
        main, every, uncorrected, _observed = results
        big, line = self._large_value()
        # the tile: the large number, its line, its corrected value, the sector value and the hint
        lines = [line]
        if big.corrected is not None:
            lines.append(
                f"corrected for \u03b5 = {big.efficiency:.2f}: "
                + format_value_with_error(big.corrected * 100, big.corrected_err * 100, "%")
            )
        lines.append(self._sector_line(main))
        hint = self._hint(excess, results)
        if hint:
            lines.append(hint)
        value = format_value_with_error(big.pme * 100, big.pme_err * 100, "%")
        self._dissociation_tile.set_value(f"{value} {STATISTICAL_ONLY}", "\n".join(lines))
        # the tooltip's "Further values": what the tile does not show
        large = f"{LARGE_EVENTS_LINE}: "
        if any(c.counted and c.label not in ("2", "3") for c in every.classes):
            large += f"{every.pme * 100:.2f} %"
            if every.corrected is not None:
                large += f", corrected {every.corrected * 100:.2f} %"
        else:
            large += "none counted"
        if every.excluded:
            large += f" (not counted: m = {_multiplicity_list([c.label for c in every.excluded])})"
        further = [large]
        share = excess.share("both up", 0)
        if share is not None:
            further.append(f"both heavier, not counted: {share * 100:.0f} % of the doubles' excess off the peaks")
        doubles, triples = excess.value("sector", 0), excess.value("sector", 1)
        width = self._dissociation_used_width()
        here = (
            f"Here: FWHM/m = {width:.2e}"
            + (" (entered)" if self._dissociation_manual_width() is not None else " (estimated)")
            + f". {self._assigned_tip(big)} Sector excess: doubles {doubles.value:+.0f} \u00b1 "
            f"{doubles.error:.0f} pairs, triples {triples.value:+.0f} \u00b1 {triples.error:.0f}; acceptance "
            f"{acceptance.central:.3f} (mean of {acceptance.n_tracks} random tracks from peak crossings, "
            f"{acceptance.mass_range[0]:.0f}\u2013{acceptance.mass_range[1]:.0f} Da); whole sector excess "
            f"taken out: {main.removed.get(2, 0.0):.0f} \u00b1 {main.removed_err.get(2, 0.0):.0f} doubles and "
            f"{main.removed.get(3, 0.0):.0f} \u00b1 {main.removed_err.get(3, 0.0):.0f} triples, "
            f"{main.pme * 100:.3f} \u00b1 {main.pme_err * 100:.3f} % (statistical; the acceptance's "
            f"uncertainty is not in it). With the events of every multiplicity {every.pme * 100:.3f} \u00b1 "
            f"{every.pme_err * 100:.3f} %; sector excess of doubles and triples without acceptance "
            f"correction and take-back {uncorrected.pme * 100:.3f} %."
        )
        if main.excluded:
            here += " Not counted in the sector value: " + "; ".join(f"{_m(c.label)} ({c.reason})" for c in main.excluded) + "."
        directions = (
            "Excess off the peaks by direction from the nearest peak crossing. Doubles: "
            + _direction_text(excess, 0)
            + ". Triples: "
            + _direction_text(excess, 1)
            + ". Only the sector is counted: a decay puts one fragment above its peak and one below, "
            "between the two peaks. Neither direction is clean in a dense spectrum: both heavier is "
            "mostly a shared delay or energy deficit (correlated delayed evaporation), but an eighth "
            "of a random decay track lies there too, and pairs delayed together fall partly into the "
            "sector."
        )
        self._dissociation_tile.setToolTip(
            "\n\n".join(["\n".join([FURTHER_VALUES, *further]), _DISSOCIATION_TOOLTIP, here, directions, _large_event_text(every)])
        )

    def _on_dissociation_failed(self, message: str) -> None:
        if not self._from_current_worker():
            return
        self._dissociation_tile.set_value("–", "failed")
        self._error_banner.show_error("Failed to estimate the PME without in-flight dissociation", message)

    def _on_dissociation_cancelled(self) -> None:
        """Cancelled with the button: the tile says so and waits for "Compute". (A cancel to start
        again with other settings is followed by `_on_dissociation_finished`.)"""
        if self._from_current_worker() and not self._dissociation_restart:
            self._dissociation_tile.set_value("–", CANCELLED_STATUS)

    def _on_dissociation_finished(self) -> None:
        if self._dissociation_restart:
            self._dissociation_restart = False
            self._recompute_dissociation()
        self._update_cancel_button()
