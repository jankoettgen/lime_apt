"""Section "Decay channels" of the Saxey view (issue #26, part 3), beside the plot (issue #96).

Shows `lime_apt.analysis.dissociation.decay_channel_excess`: per channel of the range file the
excess pairs on its decay track (corrected: peak-line veto, acceptance, side bands), in its naive
band, at its node and at its parent end, for the pairs of double and of triple events, each with
its error over events, and the automatic rating. A bar chart beside the table shows the corrected
track excess; it is a registered plot, so its data -- with every column of the table -- can be
exported. Clicking a row highlights that channel's track in the Saxey plot.

The first column, "Show" (issue #96), chooses which tracks are drawn: a check mark per channel, a
header row per parent ion whose mark switches all its channels (partly checked when only some are
on), All / None above the table, and "Only channels with signal". Until "Compute" has counted, the
tracks are drawn thin and gray ("possible"); a count then shows only the channels with signal, unless
a mark was set by hand since the dataset was set (issue #101). A channel without a track
(degenerate) is listed with its mark locked. The table lists the channels as soon as "Show decay
tracks" is on, with placeholders for the values until they are counted; the section does not open
by itself, since opening it starts the count. The marks only draw: the counts, the bar chart and
the multiplicity view's tile use every channel. The panel owns the marks (`hidden_channels`) and
reports a change (`channels_shown_changed`); the Saxey view draws from them. They belong to the
dataset's channels and are not remembered. The candidate list has the same column.

On request ("Search tracks with a parent not in the range file", part 2, stage A of issue #26) it
lists the candidates of `lime_apt.analysis.dissociation.candidate_track_search`: channels whose two
fragments are ions of the range file but whose parent is not, counted like the known ones, with the
threshold measured on null samples. They are proposals, not identifications; their tracks are drawn
dashed and numbered ?1, ?2, ...: after a search those found and rated track-like, the others on request. The
list sorts by any column (at first by significance), grays rows without signal and has a mirror test
per candidate (issue #101). `CandidateSearchWorker` computes them. Below the candidate list the Saxey
view puts the section of stage B (`add_lower_section`, `unranged_tracks_section.py`, issue #94).

The count and the candidate search run through `Dataset.shared` (`shared_decay_count`,
`shared_candidate_search`; `_shared_computations.py`): the multiplicity view's tile and this section
asking for the same count at the same time count once, the second one waits and says where the count
runs (`show_waiting`), and "Cancel" stops the count only if nobody else waits for it.

This module only displays. The computation runs in `DecayChannelWorker`, which the Saxey view
owns and starts (a worker must be an attribute of its view: `main_window.py` finds the workers of
a dataset's views there when the dataset is closed). Opening the section counts nothing: "Compute" does, a result already counted for the
settings is shown at once, and once a count has run a change of FWHM/m or of the species selection counts again by itself while the
section is open (the Saxey view decides; this module only has the button).
The peak width F = FWHM/m is estimated from the data (`estimate_relative_peak_width`) unless one
is entered; it belongs to the dataset (`Dataset.peak_width`, `_peak_width.py`), the multiplicity
view's dissociation tile shows and changes the same value, and it is not remembered. The tile
counts the channels itself (`count_decay_channels`, the same computation and result cache) when they
are not counted at its FWHM/m; the Saxey view shows that result too (`refresh_decay_from_cache`). The panel only
shows it (`show_width`) and reports an edit (`width_edited`); the Saxey view passes that on to the
dataset, whose change comes back to both views.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lime_apt.analysis.decay_tracks import DecayChannels, DecayIon
from lime_apt.analysis.dissociation import (
    BAND,
    MIN_CANDIDATE_PAIRS,
    MIRROR_BAND,
    MIRROR_CLEARANCE,
    MIRROR_END_RADIUS,
    NO_SIGNAL,
    NODE_RADIUS,
    PARENT_RADIUS,
    SIDE_BAND,
    TRACK_LIKE,
    VETO,
    CandidateSearch,
    CandidateTrack,
    ChannelExcess,
    DecayChannelExcess,
    ExcessValue,
    MirrorTest,
    PeakWidthEstimate,
    candidate_channels,
    candidate_track_search,
    decay_channel_excess,
    estimate_relative_peak_width,
)
from lime_apt.app._busy import CancellableBusyThread
from lime_apt.app._error_common import ErrorBanner
from lime_apt.app._explanation_common import CollapsibleExplanation
from lime_apt.app._gl_volume_common import wrap_controls_row
from lime_apt.app._layout_metrics import panel_splitter
from lime_apt.app._number_fields import DoubleSpinBox
from lime_apt.app._plot_common import (
    IntegerTickAxisItem,
    on_theme_changed,
    restyle_view,
    theme_color,
)
from lime_apt.app._plot_data import annotate_export
from lime_apt.app._result_cache import species_assignment_key
from lime_apt.app._shared_computations import shared_of
from lime_apt.app._shown_result import result_cleared
from lime_apt.app._table_copy import install_table_copy
from lime_apt.core.number_format import format_number
from lime_apt.core.pairs import CONTROL_MIXES, Cancelled, event_pairs

TITLE = "Decay channels"
# Beside the Saxey plot, the section can be dragged this narrow (its controls wrap, the tables
# scroll), so the plot can grow; closed, the section is not there at all, only its header button.
EXPANDED_MIN_WIDTH = 380
BARS_MIN_HEIGHT = 70
# Longest a column of a table grows to fit its text; longer texts are cut and complete in the tooltip.
MAX_COLUMN_WIDTH = 150
CONTROL_WINDOW = 100
CONTROL_SEED = 0
MULTIPLICITIES = (2, 3)
# F is shown and entered in units of 1e-3.
WIDTH_SCALE = 1e-3

_COMPUTE_TIP = (
    "Count the excess pairs of every channel, for the FWHM/m shown. Nothing is counted when the "
    "section opens (slow on large datasets: minutes for 100 million ions; can be cancelled). A "
    "result already counted for these settings is shown at once. Once it has run, a change of "
    "FWHM/m or of the species selection counts again by itself."
)
PER_CHANNEL_NOTE = (
    "In a dense isotope pattern the count per channel is not specific: the isotopologue tracks of "
    "neighboring channels lie closer than the band, and each pair goes to the nearest one. On "
    "synthetic data the sum over the channels is right to about 10 %, the split over single channels "
    "is not (of the decays put in, 68 % were counted in their own channel, the rest with neighbors)."
)
_SUMMARY = "Excess pairs on each decay channel's track, at its node and at its parent end, over the event-mixing control."
_DETAILS = (
    "The first column, \"Show\", chooses which tracks the Saxey plot draws: one mark per channel, one "
    "in each parent ion's header row for all of its channels (partly checked when only some are on), "
    "All / None above the table, and \"Only channels with signal\" once counted. Until the count the "
    "channels are only possible ones, drawn thin and gray; after it only the channels with signal are "
    "drawn (as \"Only channels with signal\" does), unless a mark was changed by hand. A channel whose "
    "fragment lies at the parent's m/n has no track: its mark is locked. The marks only draw; the "
    "counts, the bar chart and the tile \"PME without in-flight dissociation\" use every channel. The "
    "table lists the channels as soon as \"Show decay tracks\" is on, with \"–\" for the values "
    "until they are counted (button \"Compute\"; opening this section counts nothing).\n\n"
    "For every decay channel of the range file (the curves of \"Show decay tracks\") this counts how "
    "many more pairs of ions of one event lie on its track than the event-mixing control has there, "
    "separately for double and triple events. Each pair goes to the nearest channel, in units of "
    "the relative peak width F = FWHM/m: to its node if within "
    f"{NODE_RADIUS:g} F of the crossing of the two fragments' peaks, else to its parent end if "
    f"within {PARENT_RADIUS:g} F of the parent's m/n on the diagonal, else to the band within "
    f"{BAND:g} F of the track.\n\n"
    "\"Track\" is the corrected excess along the track, without its two ends. Event mixing keeps every "
    "species' own mass distribution, so an excess at a node forces a deficit along the peak lines "
    "through it; on the track that shows as artifacts of tens of sigma. Therefore pairs with an ion "
    f"within {VETO:g} F of any range are left out, the excess in each of 12 steps along the track "
    "is divided by the share of the track left visible (steps with less than half are left out; how many were evaluated is in the "
    f"tooltip of a \"Doubles\" cell), and the excess of two side bands at {SIDE_BAND[0]:g}-{SIDE_BAND[1]:g} F is "
    "subtracted. \"Band\" is the uncorrected excess within the band, for comparison.\n\n"
    f"{PER_CHANNEL_NOTE}\n\n"
    "\"Node\" and \"Parent end\" are not numbers of decays: at a node a decay right at the tip cannot "
    "be told from two fragments that evaporated together, and at the parent end the detector's dead "
    "time loses one of two ions arriving almost together. Errors are over events (a control pair "
    "counts with its real pair's event).\n\n"
    "Rating: \"track-like\" at 5 sigma or more and still 3 sigma without its largest step (spread "
    "along the track); \"concentrated\" at 5 sigma but not without that step (e.g. all of it at a "
    "parent end two channels share); \"borderline\" at 3 to 5 sigma. On a dataset without any "
    "molecular ion, hypothetical channels still reach about 20 pairs by chance: below about 20 "
    "pairs a channel cannot be told from nothing. Pairs of events of four or more ions are not "
    "counted.\n\n"
    "F is estimated from the dataset (median of the single-isotope peaks of atomic ions) and can be "
    "overwritten; the spread of the peaks used is shown beside it, and the channel sums change with it. "
    "Slow on large datasets (minutes for 100 million ions)."
)

_SEARCH_TOOLTIP = (
    "Look for decay tracks whose parent is not in the range file: every pair of ions of the range file "
    "(an ion with itself included) gives a parent by mass and charge conservation, up to charge 3+. Each "
    "such channel is counted on the doubles as above, with the known channels competing for every pair. "
    "Whether an excess is significant is measured: the same is counted in three pseudo-real samples (one "
    "control mix against the others, nothing correlated in them), and a candidate counts as found at 5 "
    "sigma or one sigma above the largest of those null values, whichever is larger, if it is spread "
    f"along its track (track-like) and holds at least {MIN_CANDIDATE_PAIRS} pairs. For speed all "
    "candidates are first screened with their dominant isotopologue tracks, then every one at 3 sigma or "
    "more there is counted exactly, however many (on a large dataset most candidates, several GB of memory). A candidate is a proposal, not an identification: several parents of nearly the same m/n "
    "can explain the same track, and the parent itself was never ranged. Slow: minutes for a few million "
    "ions, much longer for 100 million."
)

SHOW_COLUMN = 0
_SHOW_TIP = (
    "Draw this track in the Saxey plot. Only the drawing: the counts, the bar chart and the tile "
    "\"PME without in-flight dissociation\" always use every channel. Click anywhere in the cell; "
    "a click on the rest of the row highlights the track instead."
)
_SHOW_PARENT_TIP = (
    "All channels of this parent ion on or off; partly checked when only some are on. "
    "Channels that cannot be drawn stay off."
)
_DEGENERATE_TIP = (
    "Not resolvable: a fragment lies at the parent's own m/n, so the track has no length. "
    "There is no track to draw or count."
)
_NO_VALUE = "–"
_ROLE_NUMBER = Qt.ItemDataRole.UserRole  # channel (or candidate) number, on every cell of a row
_ROLE_GROUP = Qt.ItemDataRole.UserRole + 1  # index of the parent on its header row
_ROLE_SORT = Qt.ItemDataRole.UserRole + 2  # the number a candidate column sorts by
_ROLE_TRACK_STYLE = Qt.ItemDataRole.UserRole + 3  # on a header row's title: its parent's `TrackStyle`

# The line styles of `track_palette.LINE_STYLES` as Qt pens (issue #103; dashed is the candidates').
TRACK_PEN_STYLES = {
    "solid": Qt.PenStyle.SolidLine,
    "dashdot": Qt.PenStyle.DashDotLine,
    "dot": Qt.PenStyle.DotLine,
    "dashdotdot": Qt.PenStyle.DashDotDotLine,
    "dash": Qt.PenStyle.DashLine,
}
_PARENT_MARK_TIP = "Color and line style of this parent ion's decay tracks on the map."


def track_style_icon(style, size: int = 16) -> QIcon:
    """A short piece of track in `style`'s color, line style and rim, for a table row (issue #103)."""
    width = int(size * 1.75)
    pixmap = QPixmap(width, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    y = size / 2
    painter.setPen(QPen(QColor(*style.rim), size * 0.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
    painter.drawLine(1, round(y), width - 1, round(y))
    pen = QPen(QColor(*style.color), size * 0.25, TRACK_PEN_STYLES[style.style], Qt.PenCapStyle.FlatCap)
    painter.setPen(pen)
    painter.drawLine(2, round(y), width - 2, round(y))
    painter.end()
    return QIcon(pixmap)
# the column the candidate list starts sorted by, most significant first
CANDIDATE_SORT_COLUMN = 5

_CANDIDATE_SHOW_TIP = (
    "Draw this candidate's track, dashed. After a search the candidates found and rated track-like are "
    "on, the others off (also those rated track-like but below the threshold or with too few pairs); "
    "\"Show candidate tracks\" above switches all on or off. Click anywhere in the cell; a click on the "
    "rest of the row selects it and shows its number."
)
_MIRROR_TIP = (
    "A hint, not a criterion. Excess pairs within "
    f"{MIRROR_BAND:g} F of the exact track (its most abundant isotopologue combination) minus the excess "
    "within the same distance of its mirror image across the straight line in ln(m/n) between its two "
    "ends (the same distance from that line on the other side), with the significance of the "
    f"difference. Only the parts of the two curves more than {MIRROR_CLEARANCE:g} F apart and more than "
    f"{MIRROR_END_RADIUS:g} F from the node and the parent end, only pairs of doubles in the sector "
    "between the peak lines (one ion above, one below its nearest peak line), against the event-mixing "
    "control; each candidate on its own. A real track has its excess on the exact curve, not on the "
    "mirror image. On a dense map the mirror band often lies on other tracks: then the difference is "
    "small or negative although the track is real. \"too short\": the track is shorter than 12 F."
)
_CANDIDATE_COLUMNS = [
    ("Show", _CANDIDATE_SHOW_TIP),
    ("?", "Number of the candidate, as drawn with its Show mark."),
    ("Candidate", "Parent (not in the range file) -> its two fragments, which are."),
    ("Parent m/n", "Where the track ends on the diagonal (Da)."),
    ("Track", "Corrected excess along the track, doubles, +- error over events. Click the header to sort by it."),
    ("Significance", "The track excess in sigma (its error over events). Click the header to sort by it; the list starts sorted by it."),
    ("Steps", "Steps along the track that were evaluated."),
    ("Rating", "track-like / concentrated / borderline / no signal. Rows with no signal are gray."),
    ("Mirror test", _MIRROR_TIP),
    ("Null samples", "The track's significance in the three pseudo-real samples."),
    ("Found", "Above the threshold, track-like and large enough."),
    (
        "Peak at parent m/n",
        (
        "Ions in the mass spectrum where the parent itself would land, undissociated: in a window from "
        "1 FWHM below its lowest to 1 FWHM above its highest isotopologue line (at its charge), against the "
        "local background from two side bands 1 FWHM beyond it, as wide together as the window; "
        "excess +- Poisson error and in sigma. \"on a range, not evaluable\": the window overlaps a range "
        "of the file, whose ions would be counted (the number is in the cell's tooltip); \"side band on a "
        "range\": the background is too high. \"uneven background\": the two side bands differ by more "
        "than 3 sigma (a slope or a peak), the excess means little. A peak supports the parent; its lack "
        "does not rule it out (a parent that always splits leaves none)."
        ),
    ),
]

_COLUMNS = [
    ("Show", _SHOW_TIP),
    ("#", "Channel number, as in \"Show decay tracks\"."),
    ("Channel", "The two fragments, the one of lower m/q first; the parent is the header row above. The tooltip of a cell has the whole decay equation."),
    ("Doubles", "Corrected excess along the track (pairs of double events), and in sigma; the error over events and the number of steps along the track that were evaluated are in the tooltip of a cell. " + PER_CHANNEL_NOTE),
    ("Band", "Uncorrected excess in the band around the track: no veto, no side bands."),
    ("Node", "Excess at the node (both fragments at their own peaks). Not a number of decays."),
    ("Parent end", "Excess at the parent's m/n on the diagonal. Not a number of decays."),
    ("Rating", "track-like / concentrated / borderline / no signal, from the doubles."),
    ("Triples", "Corrected excess along the track, pairs of triple events, and in sigma. " + PER_CHANNEL_NOTE),
    ("T. rating", "Rating of the triples' track excess."),
]


NOT_EVALUABLE = "on a range, not evaluable"


def decay_result_key(dataset, manual_width: float | None, channels) -> tuple:
    """The result cache key of "Decay channels" (`Dataset.results`): the entered FWHM/m (None:
    estimated), the species assignment in use and the channels counted. The Saxey view stores the
    result under it; the multiplicity view's tile reads it back from there (issue #98)."""
    return ("decay_channels", manual_width, species_assignment_key(dataset.effective_ranges), tuple(c.label for c in channels))


def _pairs_text(value: float) -> str:
    """A signed excess for a cell: whole pairs from an absolute value of 1 up, one decimal below it,
    so a small excess does not read "-0" or "+0" (the CSV keeps the number as it is)."""
    return f"{value:+.1f}" if abs(value) < 1 else f"{value:+.0f}"


def peak_cell(peak) -> tuple[str, str]:
    """(text, tooltip) of the cell "Peak at parent m/n": on a range, no number, only in the tooltip."""
    if peak is None:
        return "", ""
    number = f"{_pairs_text(peak.excess)} \u00b1 {peak.error:.0f} ({peak.z:+.1f}\u03c3)"
    counts = (
        f"{format_number(peak.counts, grouped=True)} ions in {peak.window[0]:.2f}\u2013{peak.window[1]:.2f} Da against "
        f"{format_number(peak.below, grouped=True)} + {format_number(peak.above, grouped=True)} in the side bands: {number}."
    )
    if peak.on_range:
        return NOT_EVALUABLE, (
            f"The window at the parent's m/n overlaps a range of the range file: its ions are counted "
            f"too, so the excess says nothing about the parent. {counts}"
        )
    notes = [n for n, on in (("side band on a range", peak.band_on_range), ("uneven background", peak.uneven)) if on]
    return number + (f"; {', '.join(notes)}" if notes else ""), counts


def _value(v: ExcessValue | None) -> str:
    """A counted excess in a cell: pairs and sigma; the error is in the tooltip (`_value_tip`)."""
    if v is None:
        return ""
    return f"{_pairs_text(v.value)} ({v.z:+.1f}\u03c3)"


def _value_tip(v: ExcessValue | None) -> str:
    if v is None:
        return ""
    return f"{v.value:+.0f} \u00b1 {v.error:.0f} pairs ({v.z:+.1f}\u03c3), the error over events"


def mirror_cell(mirror: MirrorTest | None) -> tuple[str, str]:
    """(text, tooltip) of the cell "Mirror test": the difference exact minus mirror image and its
    significance; both bands and the share compared in the tooltip."""
    if mirror is None:
        return "too short", "The track is shorter than 12 F: no mirror test."
    d = mirror.difference
    text = f"{_pairs_text(d.value)} ({d.z:+.1f}\u03c3)"
    tip = (
        f"Exact track {mirror.exact.value:+.0f} \u00b1 {mirror.exact.error:.0f} pairs, mirror image "
        f"{mirror.mirror.value:+.0f} \u00b1 {mirror.mirror.error:.0f}; difference {d.value:+.0f} \u00b1 "
        f"{d.error:.0f} ({d.z:+.1f}\u03c3), the error over events. Compared: {mirror.separated:.0%} of the "
        "exact track (the parts more than 2 F from the mirror image). A hint, not a criterion."
    )
    return text, tip


class _SortItem(QTableWidgetItem):
    """A cell that sorts by its `_ROLE_SORT` number where it has one, else by its text."""

    def __lt__(self, other) -> bool:
        a, b = self.data(_ROLE_SORT), other.data(_ROLE_SORT)
        if a is not None and b is not None:
            return a < b
        return super().__lt__(other)


def _steps_tip(row) -> str:
    """The steps of the track that were evaluated, e.g. "12/12", with what that counts (the "Steps"
    column the table used to have)."""
    return (
        f"Steps: {row.bins_used}/{row.net.size} -- the track is evaluated in {row.net.size} steps; "
        "steps where less than half of the track is visible beside the peak lines are left out."
    )


def _prepare_table(table: QTableWidget) -> None:
    """The settings both tables share: whole rows selected one at a time, nothing editable, long texts
    cut at the cell (the full text is in the tooltip) so that the table needs no horizontal scrolling
    where its columns fit."""
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setTextElideMode(Qt.TextElideMode.ElideRight)
    table.setWordWrap(False)
    table.horizontalHeader().setMinimumSectionSize(24)


def _fit_columns(table: QTableWidget) -> None:
    """Every column as wide as its text, but at most `MAX_COLUMN_WIDTH`."""
    table.resizeColumnsToContents()
    for c in range(table.columnCount()):
        if table.columnWidth(c) > MAX_COLUMN_WIDTH:
            table.setColumnWidth(c, MAX_COLUMN_WIDTH)


def count_decay_channels(dataset, pairs, channels, rel_fwhm: float, cancel=None) -> DecayChannelExcess:
    """"Decay channels" of `dataset` at `rel_fwhm`, with the section's control (window, mixes,
    seed): the one computation behind every result stored under `decay_result_key`, whichever view
    runs it (`DecayChannelWorker`, the multiplicity view's `DissociationWorker`)."""
    epos = dataset.epos
    i, j = pairs if pairs is not None else event_pairs(epos.mult, epos.event)
    return decay_channel_excess(
        epos.m_n, epos.event, epos.mult, i, j, channels, dataset.ranges, rel_fwhm, MULTIPLICITIES,
        window=CONTROL_WINDOW, mixes=CONTROL_MIXES, seed=CONTROL_SEED, cancel=cancel,
    )  # fmt: skip


def shared_decay_count(dataset, key, origin: str, pairs, channels, rel_fwhm: float, cancel=None, on_joined=None) -> DecayChannelExcess:
    """`count_decay_channels` for the result cache key `key`, at most one at a time per dataset and
    key (`Dataset.shared`, issue #94): the tile and the Saxey view asking together count once, and
    both get the result. `origin` names the asking view; `on_joined(origin of the running count)`
    is called when a count already running is waited for instead. `cancel` stops the waiting; the
    count itself stops when nobody waits for it any more."""
    handle = shared_of(dataset).join(key, origin, lambda stop, _progress: count_decay_channels(dataset, pairs, channels, rel_fwhm, stop))
    if handle.joined and on_joined is not None:
        on_joined(handle.origin)
    return handle.wait(cancel)


def candidate_key(dataset, rel_fwhm: float | None) -> tuple:
    """The result cache key of the candidate search (stage A) at `rel_fwhm`."""
    return ("decay_candidates", rel_fwhm, species_assignment_key(dataset.effective_ranges))


def shared_candidate_search(dataset, pairs, known, rel_fwhm: float, origin: str, cancel=None, on_joined=None) -> CandidateSearch:
    """Stage A of `dataset` at `rel_fwhm` (`candidate_track_search` with the section's control), at
    most one at a time (`Dataset.shared`): the one computation behind the candidate list, whether
    its button asks for it or the search for tracks with an unranged fragment, which masks its
    tracks. `on_joined` as in `shared_decay_count`."""
    epos = dataset.epos

    def compute(stop, _progress):
        candidates = candidate_channels(dataset.effective_ranges, known)
        i, j = pairs if pairs is not None else event_pairs(epos.mult, epos.event)
        return candidate_track_search(
            epos.m_n, epos.event, epos.mult, i, j, known, candidates, dataset.ranges, rel_fwhm,
            window=CONTROL_WINDOW, mixes=CONTROL_MIXES, seed=CONTROL_SEED, cancel=stop,
        )  # fmt: skip

    handle = shared_of(dataset).join(candidate_key(dataset, float(rel_fwhm)), origin, compute)
    if handle.joined and on_joined is not None:
        on_joined(handle.origin)
    return handle.wait(cancel)


SAXEY_ORIGIN = "Saxey view"


class DecayChannelWorker(CancellableBusyThread):
    """Estimates F if none is given, then counts the channels (`shared_decay_count`); emits
    `(key, width_estimate, result)` -- the result None if no F could be estimated -- and
    `waiting(origin)` when the count already runs for another view and is waited for."""

    finished_result = Signal(object)
    failed = Signal(str)
    waiting = Signal(str)

    def __init__(self, dataset, pairs, channels, rel_fwhm, estimate, key, parent=None) -> None:
        super().__init__(parent)
        self._dataset = dataset
        self._pairs = pairs
        self._channels = channels
        self._rel_fwhm = rel_fwhm
        self._estimate = estimate
        self._key = key

    def run(self) -> None:
        epos = self._dataset.epos
        try:
            estimate = self._estimate
            if estimate is None:
                estimate = estimate_relative_peak_width(epos.m_n, self._dataset.ranges)
            rel_fwhm = self._rel_fwhm if self._rel_fwhm is not None else estimate.value
            result = None
            if rel_fwhm is not None and not self.cancel_event.is_set():
                result = shared_decay_count(
                    self._dataset, self._key, SAXEY_ORIGIN, self._pairs, self._channels, rel_fwhm, self.cancel_event, self.waiting.emit
                )
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if self.cancel_event.is_set():
            self.cancelled.emit()
            return
        self.finished_result.emit((self._key, estimate, result))


class CandidateSearchWorker(CancellableBusyThread):
    """Runs the candidate search of the ranges (`shared_candidate_search`); emits `(key, search)`,
    and `waiting(origin)` when the search already runs and is waited for."""

    finished_result = Signal(object)
    failed = Signal(str)
    waiting = Signal(str)

    def __init__(self, dataset, pairs, known, rel_fwhm, key, parent=None) -> None:
        super().__init__(parent)
        self._dataset = dataset
        self._pairs = pairs
        self._known = known
        self._rel_fwhm = rel_fwhm
        self._key = key

    def run(self) -> None:
        epos = self._dataset.epos
        try:
            rel_fwhm = self._rel_fwhm
            if rel_fwhm is None:
                rel_fwhm = estimate_relative_peak_width(epos.m_n, self._dataset.ranges).value
            if rel_fwhm is None:
                raise ValueError("No single-isotope peak to estimate FWHM/m from: enter it.")
            search = shared_candidate_search(
                self._dataset, self._pairs, self._known, rel_fwhm, SAXEY_ORIGIN, self.cancel_event, self.waiting.emit
            )
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if self.cancel_event.is_set():
            self.cancelled.emit()
            return
        self.finished_result.emit((self._key, search))


# The space between the two status texts: the width of a normal gap between two labels.
_STATUS_GAP = 12


class _StatusLabel(QLabel):
    """One line of status text, never wrapped: a text wider than the label is cut at its end with an
    ellipsis (painted; `text()` stays whole) and the whole text is the tooltip, unless the label has
    a tooltip of its own (`set_fixed_tooltip`)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWordWrap(False)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._fixed_tooltip = False

    def set_fixed_tooltip(self, tip: str) -> None:
        self._fixed_tooltip = True
        self.setToolTip(tip)

    def setText(self, text: str) -> None:
        super().setText(text)
        if not self._fixed_tooltip:
            self.setToolTip(text)
        pair = self.parentWidget()
        if isinstance(pair, _StatusPair):
            pair.relayout()

    def natural_width(self) -> int:
        """The width the whole text needs."""
        margins = self.contentsMargins()
        return self.fontMetrics().horizontalAdvance(self.text()) + margins.left() + margins.right() + 2

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, rect.width())
        painter.setPen(self.palette().windowText().color())
        painter.drawText(rect, int(self.alignment()), text)
        painter.end()


class _StatusPair(QWidget):
    """Two `_StatusLabel`s on one line: the left one has the width its text needs and the right one
    follows `_STATUS_GAP` behind it, the rest of the line stays empty. Only when both do not fit
    together is a text cut -- the left one first (the right one holds what the count did); the left
    one is gone altogether only when the right text alone fills the line."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.left = _StatusLabel(self)
        self.right = _StatusLabel(self)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(self.left.sizeHint().height())

    def sizeHint(self) -> QSize:
        return QSize(0, self.height())

    def minimumSizeHint(self) -> QSize:
        return QSize(0, self.height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.relayout()

    def relayout(self) -> None:
        width, height = self.width(), self.height()
        left, right = self.left.natural_width(), self.right.natural_width()
        if left + _STATUS_GAP + right <= width:
            left_width, right_width = left, right
        else:
            right_width = min(right, width)
            left_width = max(0, width - _STATUS_GAP - right_width)
        right_x = left_width + _STATUS_GAP if left_width else 0
        self.left.setGeometry(0, 0, left_width, height)
        self.left.setVisible(left_width > 0)
        self.right.setGeometry(right_x, 0, right_width, height)


class _CheckTable(QTableWidget):
    """A table whose first column holds check boxes (the "Show" column). A click anywhere in such a
    cell toggles it and leaves the selection alone, so the check mark only changes what is drawn
    and never highlights a track; a click elsewhere in the row selects it as usual. A mark that is
    not user checkable (a channel without a track) swallows the click."""

    def __init__(self, rows: int, columns: int, parent: QWidget | None = None) -> None:
        super().__init__(rows, columns, parent)
        self._pressed: tuple[int, int] | None = None

    def _check_cell(self, event) -> tuple[int, int] | None:
        index = self.indexAt(event.position().toPoint())
        if index.isValid() and index.column() == SHOW_COLUMN and self.item(index.row(), SHOW_COLUMN) is not None:
            return index.row(), index.column()
        return None

    def mousePressEvent(self, event) -> None:
        self._pressed = self._check_cell(event)
        if self._pressed is None:
            super().mousePressEvent(event)
        else:
            event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        if self._check_cell(event) is None:
            super().mouseDoubleClickEvent(event)
        else:
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        cell = self._check_cell(event)
        if cell is None:
            self._pressed = None
            super().mouseReleaseEvent(event)
            return
        item = self.item(*cell)
        flags = item.flags()
        if cell == self._pressed and flags & Qt.ItemFlag.ItemIsUserCheckable and flags & Qt.ItemFlag.ItemIsEnabled:
            checked = item.checkState() == Qt.CheckState.Checked
            item.setCheckState(Qt.CheckState.Unchecked if checked else Qt.CheckState.Checked)
        self._pressed = None
        event.accept()


def _check_item(state: Qt.CheckState, number=None, tip: str = "", locked: bool = False) -> QTableWidgetItem:
    """A cell of the "Show" column: a check mark, not selectable; `locked` ones cannot be switched."""
    item = QTableWidgetItem()
    item.setCheckState(state)
    item.setFlags(
        Qt.ItemFlag.NoItemFlags if locked else Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
    )
    if number is not None:
        item.setData(_ROLE_NUMBER, number)
    if tip:
        item.setToolTip(tip)
    return item


class DecayChannelsPanel(QWidget):
    """Header that expands to F, the table and the bar chart. See the module docstring."""

    expanded_changed = Signal(bool)
    width_edited = Signal(object)  # F entered, or None for the estimate ("Auto")
    channel_selected = Signal(object)  # channel number or None
    channels_shown_changed = Signal()  # a "Show" mark of the channels changed (by hand or by code)
    only_signal_requested = Signal()
    compute_requested = Signal()
    cancel_requested = Signal()
    search_requested = Signal()
    candidates_shown_changed = Signal(bool)
    candidate_selected = Signal(object)  # candidate number or None

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._result: DecayChannelExcess | None = None
        self._estimate: PeakWidthEstimate | None = None
        self._manual: float | None = None  # as shown: the entered F, None for the estimate
        # The channels listed, the ones switched off in "Show" (by number; they live here, the table
        # is drawn from them) and whether "Show decay tracks" is on (which makes the table list the
        # channels before they are counted).
        self._channels: DecayChannels | None = None
        self._hidden: set[int] = set()
        self._tracks_on = False
        self._building = False
        self._groups: list[list[int]] = []  # per parent, the numbers of its channels that can be drawn
        # Whether the marks were set by hand (a mark, a header row, All / None, "Only channels with
        # signal"): then a count keeps them; until then it shows only the channels with signal.
        self._by_hand = False
        self._parents: list[DecayIon] = []
        # Parent ion -> `TrackStyle` of its tracks on the map, shown as a mark on its header row (#103).
        self._parent_styles: dict = {}

        self._header = QToolButton(self)
        self._header.setText(TITLE)
        self._header.setCheckable(True)
        self._header.setAutoRaise(True)
        self._header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._header.setArrowType(Qt.ArrowType.RightArrow)
        self._header.setToolTip(
            _SUMMARY + " Opens the section beside the plot. Opening it counts nothing: press Compute "
            "(slow on large datasets); a result already counted for these settings is shown at once."
        )
        self._header.toggled.connect(self._on_toggled)

        self._content = QWidget(self)
        self._computing = False

        self._width_spin = DoubleSpinBox(self._content)
        self._width_spin.setRange(0.1, 50.0)
        self._width_spin.setDecimals(2)
        self._width_spin.setSingleStep(0.1)
        self._width_spin.setSuffix(" ×10⁻³")
        self._width_spin.setKeyboardTracking(False)
        self._width_spin.setSpecialValueText("auto")
        self._width_spin.setToolTip(
            "Relative peak width F = FWHM/m: the unit of every distance here (band, side bands, node "
            "and parent-end radius, peak-line veto). Estimated from the dataset unless entered (\"auto\" "
            "at the lowest step); the same value as the field FWHM/m of the multiplicity view's tile \"PME "
            "without in-flight dissociation\": a change in either shows in the other. Not remembered, "
            "since it belongs to the dataset. After a count, a change counts again by itself."
        )
        self._width_spin.valueChanged.connect(self._on_width_edited)
        self._auto_button = QPushButton("Auto", self._content)
        self._auto_button.setToolTip("Use the peak width estimated from the dataset again.")
        self._auto_button.clicked.connect(self._on_auto)
        self._status_pair = _StatusPair(self._content)
        self._width_label = self._status_pair.left
        self._status = self._status_pair.right
        self._compute_button = QPushButton("Compute", self._content)
        self._compute_button.setToolTip(_COMPUTE_TIP)
        self._compute_button.setEnabled(False)
        self._compute_button.clicked.connect(self.compute_requested)
        self._cancel_button = QPushButton("Cancel", self._content)
        self._cancel_button.setVisible(False)
        self._cancel_button.clicked.connect(self.cancel_requested)
        self._error = ErrorBanner(self._content)

        row = QHBoxLayout()
        row.addWidget(QLabel("FWHM/m:", self._content))
        row.addWidget(self._width_spin)
        row.addWidget(self._auto_button)
        row.addWidget(self._compute_button)
        row.addWidget(self._cancel_button)
        # Where FWHM/m comes from and what the count did: one line of its own, in the full width.
        status_row = QHBoxLayout()
        status_row.setContentsMargins(0, 0, 0, 0)
        status_row.addWidget(self._status_pair)

        self._table = _CheckTable(0, len(_COLUMNS), self._content)
        install_table_copy(self._table)  # Ctrl+C / Copy: the selected cells as text (issue #118)
        for k, (name, tip) in enumerate(_COLUMNS):
            item = QTableWidgetItem(name)
            item.setToolTip(tip)
            self._table.setHorizontalHeaderItem(k, item)
        _prepare_table(self._table)
        self._table.itemSelectionChanged.connect(self._on_selection)
        self._table.itemChanged.connect(self._on_item_changed)

        # Which tracks are drawn: All / None / "Only channels with signal" above the table.
        self._all_button = QPushButton("All", self._content)
        self._all_button.setToolTip("Draw the tracks of all channels (those that have one).")
        self._all_button.clicked.connect(self._on_all)
        self._none_button = QPushButton("None", self._content)
        self._none_button.setToolTip("Draw no channel's track. Candidate tracks have their own marks below.")
        self._none_button.clicked.connect(self._on_none)
        self._only_signal_button = QPushButton("Only channels with signal", self._content)
        self._only_signal_button.setToolTip(
            "Draw only the channels whose track shows an excess (rated track-like, concentrated or "
            "borderline in the doubles) and turn \"Show decay tracks\" on. Sets the marks once; change "
            "them by hand afterwards. Needs the counted result."
        )
        self._only_signal_button.setEnabled(False)
        self._only_signal_button.clicked.connect(self.only_signal_requested)
        self._table_hint = QLabel("Tracks drawn:", self._content)
        select_row = QHBoxLayout()
        select_row.addWidget(self._table_hint)
        select_row.addWidget(self._all_button)
        select_row.addWidget(self._none_button)
        select_row.addWidget(self._only_signal_button)

        self._plot = pg.PlotWidget(self._content, axisItems={"bottom": IntegerTickAxisItem("bottom")})
        self._plot.setLabel("bottom", "Channel")
        self._plot.setLabel("left", "Corrected track excess (pairs)")
        self._plot.addLegend(offset=(10, 10))
        self._plot.setMinimumHeight(BARS_MIN_HEIGHT)
        self._bars: list = []
        # Before a count the chart has nothing to show: no axes, a hint in the middle instead.
        self._bars_hint = pg.TextItem("", anchor=(0.5, 0.5))
        self._plot.addItem(self._bars_hint, ignoreBounds=True)

        table_box = QWidget(self._content)
        table_layout = QVBoxLayout(table_box)
        table_layout.setContentsMargins(0, 0, 0, 0)
        table_layout.addWidget(wrap_controls_row(select_row))
        table_layout.addWidget(self._table, 1)

        self._explanation = CollapsibleExplanation(_SUMMARY, _DETAILS, self._content)

        content_layout = QVBoxLayout(self._content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.addWidget(wrap_controls_row(row))
        content_layout.addLayout(status_row)
        content_layout.addWidget(self._error)
        content_layout.addWidget(self._explanation)

        # Part 2, stage A: tracks whose parent is not in the range file, on request.
        self._search: CandidateSearch | None = None
        self._search_button = QPushButton("Search tracks with a parent not in the range file (slow)", self._content)
        self._search_button.setToolTip(_SEARCH_TOOLTIP)
        self._search_button.clicked.connect(self.search_requested)
        self._show_candidates_checkbox = QCheckBox("Show candidate tracks", self._content)
        self._show_candidates_checkbox.setToolTip(
            "Draw the tracks of all candidates listed, dashed and numbered ?1, ?2, ...: proposals, not "
            "identifications. Switches all on or off; each candidate has its own mark in the list below "
            "(after a search those found and track-like are on), and this one is checked when all of them are on."
        )
        self._show_candidates_checkbox.setEnabled(False)
        self._show_candidates_checkbox.toggled.connect(self._on_all_candidates_toggled)
        self._syncing_candidates = False
        self._search_status = QLabel(self._content)
        self._search_status.setWordWrap(True)
        search_row = QHBoxLayout()
        search_row.addWidget(self._search_button)
        search_row.addWidget(self._show_candidates_checkbox)
        search_row.addWidget(self._search_status, 1)
        self._candidates_table = _CheckTable(0, len(_CANDIDATE_COLUMNS), self._content)
        install_table_copy(self._candidates_table)  # Ctrl+C / Copy: the selected cells as text (issue #118)
        for k, (name, tip) in enumerate(_CANDIDATE_COLUMNS):
            item = QTableWidgetItem(name)
            item.setToolTip(tip)
            self._candidates_table.setHorizontalHeaderItem(k, item)
        _prepare_table(self._candidates_table)
        self._candidates_table.itemSelectionChanged.connect(self._on_candidate_selection)
        self._candidates_table.itemChanged.connect(self._on_candidate_item_changed)
        self._candidates_table.setVisible(False)
        content_layout.addWidget(wrap_controls_row(search_row))
        # One above the other, the borders movable: the channels, the candidates, the bar chart in
        # the full width of the section.
        lower = panel_splitter(QSplitter(Qt.Orientation.Vertical, self._content))
        lower.addWidget(table_box)
        lower.addWidget(self._candidates_table)
        lower.addWidget(self._plot)
        lower.setStretchFactor(0, 3)
        lower.setStretchFactor(1, 2)
        lower.setStretchFactor(2, 2)
        lower.setChildrenCollapsible(False)
        lower.setSizes([300, 150, 200])  # proportions; the first layout scales them (the candidates stay hidden until a search)
        content_layout.addWidget(lower, 1)
        self._lower = lower

        # In a scroll area, so that the section's own minimum height (the rows, the tables, the chart)
        # does not become the window's: a short window scrolls the section (`tests/test_window_size.py`).
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self._content)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll, 1)
        self.setMinimumWidth(EXPANDED_MIN_WIDTH)
        on_theme_changed(self._apply_theme)
        self._apply_theme()
        self._show_width()
        self.setVisible(False)  # collapsed: only the header button (`header_button`) is shown

    # --- state ---------------------------------------------------------------------------------

    def header_button(self) -> QToolButton:
        """The button that opens and closes the section. The Saxey view puts it into its control
        row, so a closed section takes no room beside the plot at all."""
        return self._header

    def is_expanded(self) -> bool:
        return self._header.isChecked()

    def set_expanded(self, expanded: bool) -> None:
        self._header.setChecked(expanded)

    def channel_table(self) -> QTableWidget:
        """The table of the decay channels (the view sizes the section by its columns, issue #149)."""
        return self._table

    def plot_widget(self) -> pg.PlotWidget:
        return self._plot

    def result(self) -> DecayChannelExcess | None:
        return self._result

    def manual_width(self) -> float | None:
        """F entered, as shown, or None for the estimate."""
        return self._manual

    def set_manual_width(self, rel_fwhm: float | None) -> None:
        """Enter F (None: back to the estimate), as the field and "Auto" do."""
        self._manual = None if rel_fwhm is None else float(rel_fwhm)
        self._show_width()
        self.width_edited.emit(self._manual)

    def width_estimate(self) -> PeakWidthEstimate | None:
        return self._estimate

    def show_width(self, manual: float | None, estimate: PeakWidthEstimate | None) -> None:
        """Show the dataset's F: entered (`manual`) or estimated (`estimate`, None if not yet made)."""
        self._manual = manual
        self._estimate = estimate
        self._show_width()

    def reset(self) -> None:
        """A new dataset: no estimate, no manual F, no result."""
        self._estimate = None
        self._manual = None
        self._channels = None
        self._hidden = set()
        self._by_hand = False
        self.clear()
        self._show_width()

    def _show_width(self) -> None:
        self._width_spin.blockSignals(True)
        if self._manual is not None:
            self._width_spin.setValue(self._manual / WIDTH_SCALE)
        elif self._estimate is not None and self._estimate.value is not None:
            self._width_spin.setValue(self._estimate.value / WIDTH_SCALE)
        else:
            self._width_spin.setValue(self._width_spin.minimum())  # shows "auto"
        self._width_spin.blockSignals(False)
        est = self._estimate
        if est is None:
            self._width_label.setText("estimated when computed")
        elif est.value is None:
            self._width_label.setText("no single-isotope peak to estimate it from: enter it")
        else:
            lo, hi = est.spread
            source = "entered; estimate" if self._manual is not None else "estimated"
            self._width_label.setText(
                f"{source} {est.value / WIDTH_SCALE:.2f}×10⁻³ from {len(est.peaks)} peaks "
                f"({lo / WIDTH_SCALE:.2f}–{hi / WIDTH_SCALE:.2f})"
            )
        self._auto_button.setEnabled(self._manual is not None)
        self._width_label.set_fixed_tooltip(width_estimate_text(est))

    def _on_width_edited(self, value: float) -> None:
        # the lowest step reads "auto": back to the estimate
        self.set_manual_width(None if value <= self._width_spin.minimum() else value * WIDTH_SCALE)

    def _on_auto(self) -> None:
        if self._manual is None:
            return
        self.set_manual_width(None)

    def _on_toggled(self, expanded: bool) -> None:
        self._header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.setVisible(expanded)  # closed: no room beside the plot
        self.expanded_changed.emit(expanded)

    # --- display ---------------------------------------------------------------------------------

    def show_computing(self) -> None:
        self._error.clear()
        self._computing = True
        self._status.setText("Computing (doubles and triples, against the event-mixing control)…")
        self._cancel_button.setVisible(True)
        self._update_compute_enabled()

    def show_waiting(self, origin: str) -> None:
        """The count runs for another view already: this one waits for its result."""
        self._status.setText(f"Counting in the {origin}: waiting for its result…")

    def set_cancel_visible(self, visible: bool) -> None:
        self._cancel_button.setVisible(visible)

    def add_lower_section(self, widget: QWidget) -> None:
        """Put `widget` below the candidate list, above the bar chart (the stage-B hit list)."""
        widget.setParent(self._content)
        self._lower.insertWidget(2, widget)
        self._lower.setStretchFactor(2, 2)

    def show_idle(self, text: str = "") -> None:
        self._computing = False
        self._status.setText(text)
        self._cancel_button.setVisible(False)
        self._update_compute_enabled()

    def _update_compute_enabled(self) -> None:
        has_channels = self._channels is not None and bool(self._channels.channels)
        self._compute_button.setEnabled(has_channels and not self._computing)

    def show_error(self, message: str) -> None:
        self.show_idle()
        self._error.show_error("Failed to compute the decay channels", message)

    def clear(self) -> None:
        result_cleared(self)  # issue #137, `_shown_result`
        self._result = None
        for item in self._bars:
            self._plot.removeItem(item)
        self._bars = []
        self._render()
        self._update_bars_hint()
        self.show_idle()

    def bars_hint(self) -> str:
        """The hint shown in the middle of the empty bar chart, "" while it shows bars."""
        return self._bars_hint.toPlainText() if self._bars_hint.isVisible() else ""

    def _update_bars_hint(self) -> None:
        """No bars: hide the axes and say why in the middle (a count is missing, or there is no
        channel to show); bars: the axes."""
        if self._bars:
            text = ""
        elif self._result is None:
            has_channels = self._channels is not None and bool(self._channels.channels)
            text = "press Compute" if has_channels else "no decay channel"
        else:
            text = "no channel with a track to show"
        item = self._plot.getPlotItem()
        if text:
            self._plot.setRange(xRange=(0, 1), yRange=(0, 1), padding=0)
            self._bars_hint.setPos(0.5, 0.5)
            self._bars_hint.setColor(theme_color("foreground"))
            self._bars_hint.setText(text)
        for axis in ("left", "bottom"):
            item.showAxis(axis, show=not text)
        self._bars_hint.setVisible(bool(text))
        if not text:
            self._plot.enableAutoRange()

    def show_result(self, result: DecayChannelExcess | None) -> None:
        self.clear()
        self._result = result
        if result is None:
            self.show_idle("Enter FWHM/m to compute.")
            return
        self._render()
        self._draw_bars(result)
        self._update_bars_hint()
        doubles = result.of(2)
        n = doubles.n_real_pairs if doubles else 0
        self.show_idle(f"F = {result.rel_fwhm / WIDTH_SCALE:.2f}×10⁻³; {format_number(n, grouped=True)} pairs of doubles used.")

    # --- the table: channels grouped by parent, "Show" marks, the counted values -----------------------

    def set_channels(self, channels: DecayChannels | None, tracks_on: bool) -> None:
        """The channels of the current ranges (None without a range file) and whether "Show decay
        tracks" is on. The table lists them as soon as the tracks are on or a result exists, with
        placeholders for the values until they are counted."""
        self._channels = channels
        self._tracks_on = tracks_on
        self._hidden &= {c.number for c in channels.channels} if channels is not None else set()
        self._update_compute_enabled()
        self._render()
        self._update_bars_hint()

    def set_tracks_on(self, tracks_on: bool) -> None:
        if tracks_on != self._tracks_on:
            self._tracks_on = tracks_on
            self._render()

    def _listed(self) -> bool:
        has_channels = self._channels is not None and bool(self._channels.channels)
        return has_channels and (self._tracks_on or self._result is not None)

    def hidden_channels(self) -> set[int]:
        """Numbers of the channels whose "Show" mark is off (a copy)."""
        return set(self._hidden)

    def shown_channels(self) -> set[int]:
        """Numbers of the channels whose track is drawn: has a track and its mark is on."""
        if self._channels is None:
            return set()
        return {c.number for c in self._channels.channels if not c.degenerate and c.number not in self._hidden}

    def set_channel_shown(self, number: int, shown: bool) -> None:
        """Set the mark of channel `number`, as a click does (a channel without a track stays off)."""
        self._by_hand = True
        self._set_shown({number}, shown)

    def set_all_shown(self, shown: bool) -> None:
        """All / None."""
        if self._channels is not None:
            self._by_hand = True
            self._set_shown({c.number for c in self._channels.channels}, shown)

    def marks_set_by_hand(self) -> bool:
        """Whether a mark was changed by hand since the dataset was set (a count then keeps them)."""
        return self._by_hand

    def show_only(self, numbers, by_hand: bool = True) -> None:
        """Marks on for `numbers` only; `by_hand` False for the default after a count."""
        if self._channels is None:
            return
        self._by_hand = self._by_hand or by_hand
        keep = set(numbers)
        self._hidden = {c.number for c in self._channels.channels if not c.degenerate and c.number not in keep}
        self._sync_marks()
        self.channels_shown_changed.emit()

    def _set_shown(self, numbers: set[int], shown: bool) -> None:
        if self._channels is None:
            return
        drawable = {c.number for c in self._channels.channels if not c.degenerate} & set(numbers)
        before = set(self._hidden)
        self._hidden = (self._hidden - drawable) if shown else (self._hidden | drawable)
        self._sync_marks()
        if self._hidden != before:
            self.channels_shown_changed.emit()

    def _on_all(self) -> None:
        self.set_all_shown(True)

    def _on_none(self) -> None:
        self.set_all_shown(False)

    def _sync_marks(self) -> None:
        """Set every mark and header mark of the table from `_hidden`."""
        if not self._listed():
            return
        self._building = True
        try:
            for r in range(self._table.rowCount()):
                item = self._table.item(r, SHOW_COLUMN)
                number = item.data(_ROLE_NUMBER)
                if number is not None and item.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                    item.setCheckState(Qt.CheckState.Unchecked if number in self._hidden else Qt.CheckState.Checked)
            self._sync_headers()
        finally:
            self._building = False

    def _sync_headers(self) -> None:
        for r in range(self._table.rowCount()):
            item = self._table.item(r, SHOW_COLUMN)
            group = item.data(_ROLE_GROUP)
            if group is None or not self._groups[group]:
                continue
            on = [n not in self._hidden for n in self._groups[group]]
            if all(on):
                state = Qt.CheckState.Checked
            elif not any(on):
                state = Qt.CheckState.Unchecked
            else:
                state = Qt.CheckState.PartiallyChecked
            item.setCheckState(state)

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._building or item.column() != SHOW_COLUMN:
            return
        group = item.data(_ROLE_GROUP)
        if group is not None:
            if item.checkState() == Qt.CheckState.PartiallyChecked:
                return  # set by `_sync_headers`
            self._by_hand = True
            self._set_shown(set(self._groups[group]), item.checkState() == Qt.CheckState.Checked)
            return
        number = item.data(_ROLE_NUMBER)
        if number is None or not item.flags() & Qt.ItemFlag.ItemIsUserCheckable:
            return  # a channel without a track: nothing to switch
        self._by_hand = True
        self._set_shown({number}, item.checkState() == Qt.CheckState.Checked)

    def _render(self) -> None:
        """Draw the table from the channels, the marks and the result."""
        table = self._table
        self._building = True
        try:
            table.setRowCount(0)
            table.clearSpans()
            self._groups = []
            self._parents = []
            self._only_signal_button.setEnabled(self._result is not None and self._listed())
            if not self._listed():
                return
            ncols = table.columnCount()
            doubles = self._result.of(2) if self._result is not None else None
            triples = self._result.of(3) if self._result is not None else None
            rows2 = {c.channel.number: c for c in doubles.channels} if doubles is not None else {}
            rows3 = {c.channel.number: c for c in triples.channels} if triples is not None else {}
            for parent in self._channels.parents:
                members = [c for c in self._channels.channels if c.parent == parent]
                group = len(self._groups)
                self._groups.append([c.number for c in members if not c.degenerate])
                self._parents.append(parent)
                r = table.rowCount()
                table.insertRow(r)
                locked = not self._groups[group]  # only channels without a track: nothing to switch
                header = _check_item(
                    Qt.CheckState.Unchecked if locked else Qt.CheckState.Checked, tip=_DEGENERATE_TIP if locked else _SHOW_PARENT_TIP, locked=locked
                )
                header.setData(_ROLE_GROUP, group)
                table.setItem(r, SHOW_COLUMN, header)
                title = QTableWidgetItem(f"{parent.display_label}  (m/n {parent.mass_to_charge:.1f} Da)")
                font = title.font()
                font.setBold(True)
                title.setFont(font)
                title.setFlags(Qt.ItemFlag.ItemIsEnabled)
                table.setItem(r, 1, title)
                table.setSpan(r, 1, 1, ncols - 1)
                for ch in members:
                    r = table.rowCount()
                    table.insertRow(r)
                    self._fill_channel_row(r, ch, rows2.get(ch.number), rows3.get(ch.number))
            self._sync_headers()
            self._apply_parent_marks()
            _fit_columns(table)
        finally:
            self._building = False

    def set_parent_styles(self, styles: dict) -> None:
        """The `TrackStyle` of each parent's tracks as drawn on the map (empty: no marks, e.g. while
        the tracks are only possible ones, drawn gray). Each header row shows its parent's as a mark."""
        if styles == self._parent_styles:
            return
        self._parent_styles = dict(styles)
        building, self._building = self._building, True
        try:
            self._apply_parent_marks()
        finally:
            self._building = building

    def parent_style(self, parent: DecayIon):
        """The `TrackStyle` the header row of `parent` shows, None without a mark."""
        item = self._table.item(self.row_of_group(parent), 1)
        return item.data(_ROLE_TRACK_STYLE) if item is not None else None

    def _apply_parent_marks(self) -> None:
        for r in range(self._table.rowCount()):
            group = self._table.item(r, SHOW_COLUMN).data(_ROLE_GROUP)
            title = self._table.item(r, 1)
            if group is None or title is None:
                continue
            style = self._parent_styles.get(self._parents[group])
            title.setData(_ROLE_TRACK_STYLE, style)
            title.setData(Qt.ItemDataRole.DecorationRole, track_style_icon(style) if style is not None else None)
            title.setToolTip(_PARENT_MARK_TIP if style is not None else "")

    def _fill_channel_row(self, r: int, ch, row, tri) -> None:
        equation = f"\u2192 {ch.fragment_a.display_label} + {ch.fragment_b.display_label}"  # the parent is the header row
        head = [(str(ch.number), ""), (equation, ch.equation)]
        if ch.degenerate:
            cells = head + [("not resolvable", _DEGENERATE_TIP)] + [("", "")] * 6
        elif row is None:
            cells = head + [(_NO_VALUE, "")] * 7
        else:
            cells = head + [
                (_value(row.track), _value_tip(row.track) + "\n" + _steps_tip(row)),
                (_value(row.naive_band), _value_tip(row.naive_band)),
                (_value(row.node), _value_tip(row.node)),
                (_value(row.parent_end), _value_tip(row.parent_end)),
                (row.rating, ""),
                (_value(tri.track) if tri is not None else "", _value_tip(tri.track) if tri is not None else ""),
                (tri.rating if tri is not None else "", ""),
            ]  # fmt: skip
        state = Qt.CheckState.Unchecked if ch.degenerate or ch.number in self._hidden else Qt.CheckState.Checked
        self._table.setItem(r, SHOW_COLUMN, _check_item(state, ch.number, _DEGENERATE_TIP if ch.degenerate else "", ch.degenerate))
        for c, (text, tip) in enumerate(cells, start=1):
            item = QTableWidgetItem(text)
            item.setData(_ROLE_NUMBER, ch.number)
            tip = tip or (_DEGENERATE_TIP if ch.degenerate else text)
            if tip:
                item.setToolTip(tip)
            self._table.setItem(r, c, item)

    def row_of_channel(self, number: int) -> int:
        """The table row of channel `number`; ValueError if it is not listed."""
        for r in range(self._table.rowCount()):
            if self._table.item(r, SHOW_COLUMN).data(_ROLE_GROUP) is None and self._table.item(r, SHOW_COLUMN).data(_ROLE_NUMBER) == number:
                return r
        raise ValueError(f"channel {number} is not listed")

    def row_of_group(self, parent: DecayIon) -> int:
        """The header row of `parent`; ValueError if it is not listed."""
        index = self._parents.index(parent)
        for r in range(self._table.rowCount()):
            if self._table.item(r, SHOW_COLUMN).data(_ROLE_GROUP) == index:
                return r
        raise ValueError(f"{parent.label} is not listed")

    def _draw_bars(self, result: DecayChannelExcess) -> None:
        width = 0.38
        for offset, m, name, color in ((-0.2, 2, "doubles", theme_color("accent")), (0.2, 3, "triples", theme_color("curve_successive"))):
            res = result.of(m)
            if res is None:
                continue
            rows = [c for c in res.channels if c.track is not None]
            if not rows:
                continue
            x = np.array([c.channel.number for c in rows], dtype=float)
            y = np.array([c.track.value for c in rows])
            e = np.array([c.track.error for c in rows])
            bars = pg.BarGraphItem(x=x + offset, height=y, width=width, brush=color, name=name)
            annotate_export(bars, name=f"{name} (pairs of events of {m} ions)", x=x, columns=_export_columns(rows))
            errors = pg.ErrorBarItem(x=x + offset, y=y, height=2 * e, beam=0.12, pen=pg.mkPen(theme_color("foreground")))
            annotate_export(errors, exclude=True)
            self._plot.addItem(bars)
            self._plot.addItem(errors)
            self._bars += [bars, errors]

    def _apply_theme(self, *_args) -> None:
        restyle_view(self._plot)
        self._color_candidate_rows()
        if self._result is not None:
            for item in self._bars:
                self._plot.removeItem(item)
            self._bars = []
            self._draw_bars(self._result)
        self._update_bars_hint()

    def _on_selection(self) -> None:
        if self._building:
            return
        numbers = [i.data(_ROLE_NUMBER) for i in self._table.selectedItems() if i.data(_ROLE_NUMBER) is not None]
        self.channel_selected.emit(numbers[0] if numbers else None)

    def select_channel(self, number: int | None) -> None:
        """Select the row of channel `number` (None: none), as a click does."""
        if number is None:
            self._table.clearSelection()
            return
        try:
            self._table.selectRow(self.row_of_channel(number))
        except ValueError:
            pass

    def table_text(self) -> list[list[str]]:
        """The channel rows as shown, without the "Show" column and the parents' header rows (for
        tests and the report)."""
        rows = []
        for r in range(self._table.rowCount()):
            if self._table.item(r, SHOW_COLUMN).data(_ROLE_GROUP) is None:
                rows.append([self._table.item(r, c).text() for c in range(1, self._table.columnCount())])
        return rows

    # --- candidates (part 2, stage A) ------------------------------------------------------------

    def candidates_shown(self) -> bool:
        """Whether any candidate's track is to be drawn."""
        return bool(self.shown_candidates())

    def shown_candidates(self) -> set[int]:
        """Numbers of the candidates whose "Show" mark is on."""
        table = self._candidates_table
        return {
            item.data(_ROLE_NUMBER)
            for item in (table.item(r, SHOW_COLUMN) for r in range(table.rowCount()))
            if item.flags() & Qt.ItemFlag.ItemIsUserCheckable and item.checkState() == Qt.CheckState.Checked
        }

    def row_of_candidate(self, number: int) -> int:
        """The row of candidate `number` in the list; ValueError if it is not there."""
        table = self._candidates_table
        for r in range(table.rowCount()):
            if table.item(r, SHOW_COLUMN).data(_ROLE_NUMBER) == number:
                return r
        raise ValueError(f"candidate {number} is not listed")

    def _candidate_mark_items(self) -> list[QTableWidgetItem]:
        table = self._candidates_table
        items = (table.item(r, SHOW_COLUMN) for r in range(table.rowCount()))
        return [item for item in items if item.flags() & Qt.ItemFlag.ItemIsUserCheckable]

    def _on_all_candidates_toggled(self, checked: bool) -> None:
        """The global mark: all candidates listed on or off."""
        if self._syncing_candidates:
            return
        self._syncing_candidates = True
        try:
            for item in self._candidate_mark_items():
                item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        finally:
            self._syncing_candidates = False
        self.candidates_shown_changed.emit(checked)

    def _on_candidate_item_changed(self, item: QTableWidgetItem) -> None:
        if self._syncing_candidates or item.column() != SHOW_COLUMN:
            return
        self._sync_all_candidates_mark()
        self.candidates_shown_changed.emit(self.candidates_shown())

    def _sync_all_candidates_mark(self) -> None:
        """The global mark has two states: checked when every candidate listed is on, else not."""
        items = self._candidate_mark_items()
        on = [item.checkState() == Qt.CheckState.Checked for item in items]
        state = Qt.CheckState.Checked if items and all(on) else Qt.CheckState.Unchecked
        self._syncing_candidates = True
        try:
            self._show_candidates_checkbox.setCheckState(state)
        finally:
            self._syncing_candidates = False

    def search(self) -> CandidateSearch | None:
        return self._search

    def show_search_running(self) -> None:
        self._search_button.setEnabled(False)
        self._search_status.setText("Searching (screening every candidate, then counting every one at 3σ or more exactly)…")
        self._cancel_button.setVisible(True)

    def show_search_waiting(self, origin: str) -> None:
        self._search_status.setText(f"Searching in the {origin} already: waiting for its result…")

    def show_search_idle(self, text: str = "") -> None:
        self._search_button.setEnabled(True)
        self._search_status.setText(text)

    def clear_candidates(self) -> None:
        self._search = None
        self._syncing_candidates = True
        try:
            self._candidates_table.setRowCount(0)
            self._show_candidates_checkbox.setCheckState(Qt.CheckState.Unchecked)
        finally:
            self._syncing_candidates = False
        self._candidates_table.setVisible(False)
        self._show_candidates_checkbox.setEnabled(False)
        self.show_search_idle()

    def show_candidates(self, search: CandidateSearch) -> None:
        """List every candidate counted exactly; the marks of those found and rated track-like on, the
        others off (issue #101). Sorted by the column the list was sorted by, at first by significance."""
        self._search = search
        rows = search.candidates
        table = self._candidates_table
        header = table.horizontalHeader()
        if table.isSortingEnabled():
            column, order = header.sortIndicatorSection(), header.sortIndicatorOrder()
        else:
            column, order = CANDIDATE_SORT_COLUMN, Qt.SortOrder.DescendingOrder
        table.setSortingEnabled(False)  # rows filled in place, sorted once at the end
        self._syncing_candidates = True
        try:
            table.setRowCount(len(rows))
            for r, cand in enumerate(rows):
                for c, (text, tip, key) in enumerate(_candidate_cells(cand), start=1):
                    item = _SortItem(text)
                    item.setData(_ROLE_NUMBER, cand.channel.number)
                    if key is not None:
                        item.setData(_ROLE_SORT, key)
                    item.setToolTip(tip)
                    table.setItem(r, c, item)
                on = cand.found and cand.excess.rating == TRACK_LIKE
                mark = _check_item(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked, cand.channel.number)
                table.setItem(r, SHOW_COLUMN, mark)
            self._sync_all_candidates_mark()
            self._syncing_candidates = True
        finally:
            self._syncing_candidates = False
        header.setSortIndicator(column, order)
        table.setSortingEnabled(True)
        table.sortItems(column, order)
        self._color_candidate_rows()
        _fit_columns(table)
        table.setVisible(bool(rows))
        self._show_candidates_checkbox.setEnabled(bool(rows))
        n_track_like = sum(c.excess.rating == TRACK_LIKE for c in rows)
        n_drawn = sum(c.found and c.excess.rating == TRACK_LIKE for c in rows)
        self.show_search_idle(
            f"{len(search.found)} found of {search.n_candidates} candidates ({len(rows)} counted exactly, "
            f"{n_track_like} track-like, {n_drawn} of them found and drawn); threshold {search.threshold:.1f}\u03c3, null samples up to "
            f"{search.null_z_max:.1f}\u03c3. A proposal, not an identification."
        )

    def _color_candidate_rows(self) -> None:
        """Rows below "borderline" (no signal) gray; the others in the table's own text color."""
        table = self._candidates_table
        if self._search is None or not table.rowCount():
            return
        ratings = {c.channel.number: c.excess.rating for c in self._search.candidates}
        gray = QBrush(QColor(*theme_color("neutral_curve")[:3]))
        for r in range(table.rowCount()):
            dim = ratings.get(table.item(r, SHOW_COLUMN).data(_ROLE_NUMBER)) == NO_SIGNAL
            for c in range(1, table.columnCount()):
                item = table.item(r, c)
                if dim:
                    item.setForeground(gray)
                else:
                    item.setData(Qt.ItemDataRole.ForegroundRole, None)

    def candidate_rows_dimmed(self) -> set[int]:
        """Numbers of the candidates whose row is gray (for tests)."""
        table = self._candidates_table
        return {
            table.item(r, SHOW_COLUMN).data(_ROLE_NUMBER)
            for r in range(table.rowCount())
            if table.item(r, 1).data(Qt.ItemDataRole.ForegroundRole) is not None
        }

    def _on_candidate_selection(self) -> None:
        numbers = [i.data(_ROLE_NUMBER) for i in self._candidates_table.selectedItems() if i.data(_ROLE_NUMBER) is not None]
        self.candidate_selected.emit(numbers[0] if numbers else None)

    def select_candidate(self, number: int | None) -> None:
        """Select the row of candidate `number` (None: none), as a click does."""
        if number is None:
            self._candidates_table.clearSelection()
            return
        try:
            self._candidates_table.selectRow(self.row_of_candidate(number))
        except ValueError:
            pass

    def plot_parameters(self) -> dict:
        result = self._result
        out = {
            "FWHM/m": None if result is None else result.rel_fwhm,
            "FWHM/m from": "entered" if self._manual is not None else "estimated (median of single-isotope peaks of atomic ions)",
            "band [FWHM]": BAND,
            "side bands [FWHM]": f"{SIDE_BAND[0]:g}-{SIDE_BAND[1]:g}",
            "node radius [FWHM]": NODE_RADIUS,
            "parent-end radius [FWHM]": PARENT_RADIUS,
            "peak-line veto [FWHM]": VETO,
            "multiplicities": "2 and 3, each against its own event-mixing control",
            "control window [multiple events]": CONTROL_WINDOW,
            "control mixes": CONTROL_MIXES,
            "control seed": CONTROL_SEED,
            "errors": "over events (a control pair counts with its real pair's event)",
        }
        est = self._estimate
        if est is not None and est.value is not None:
            out["FWHM/m estimate"] = est.value
            out["FWHM/m estimate: peaks"] = "; ".join(f"{label} {mz:.3f} Da {w:.2e}" for label, mz, w, _ in est.peaks)
        return out


def _candidate_cells(cand: CandidateTrack) -> list[tuple[str, str, float | None]]:
    """(text, tooltip, sort key) of every cell of a candidate's row after "Show"."""
    ch, x = cand.channel, cand.excess
    track = x.track
    mirror_text, mirror_tip = mirror_cell(cand.mirror)
    peak_text, peak_tip = peak_cell(cand.parent_peak)
    nulls = ", ".join(f"{z:+.1f}\u03c3" for z in cand.null_z)
    return [
        (f"?{ch.number}", f"?{ch.number}", float(ch.number)),
        (ch.equation, ch.equation, None),
        (f"{ch.parent.mass_to_charge:.1f}", f"{ch.parent.mass_to_charge:.3f} Da", float(ch.parent.mass_to_charge)),
        (f"{track.value:+.0f} \u00b1 {track.error:.0f}", _value_tip(track), float(track.value)),
        (f"{track.z:+.1f}\u03c3", _value_tip(track), float(track.z)),
        (f"{x.bins_used}/{x.net.size}", _steps_tip(x), float(x.bins_used)),
        (x.rating, x.rating, None),
        (mirror_text, mirror_tip, float(cand.mirror.difference.z) if cand.mirror is not None else float("-inf")),
        (nulls, nulls, max(cand.null_z, default=float("-inf"))),
        ("yes" if cand.found else "", "found" if cand.found else "not found", float(cand.found)),
        (peak_text, peak_tip, None),
    ]


def width_estimate_text(estimate: PeakWidthEstimate | None) -> str:
    """The peaks behind an FWHM/m estimate and the ones left out, with why, for a tooltip."""
    if estimate is None:
        return "FWHM/m is estimated from the dataset when the section computes."
    lines = [
        (
            "FWHM/m estimate: median of the half-maximum widths of the single-isotope peaks of atomic ions "
            f"(at least 1000 ions, no isobar or other ion in the range). Used ({len(estimate.peaks)}):"
        )
    ]
    lines += [f"  {label}  {mz:.3f} Da  FWHM/m {w * 1e3:.2f}×10⁻³  ({format_number(n, grouped=True)} ions)" for label, mz, w, n in estimate.peaks]
    if estimate.skipped:
        lines.append(f"Left out ({len(estimate.skipped)}):")
        lines += [f"  {label}: {reason}" for label, reason in estimate.skipped]
    return "\n".join(lines)


def _export_columns(rows: list[ChannelExcess]) -> dict:
    def col(get):
        return np.array([get(c) for c in rows], dtype=float)

    return {
        "channel": np.array([c.channel.label for c in rows], dtype=object),
        "track error [pairs]": col(lambda c: c.track.error),
        "steps used": col(lambda c: c.bins_used),
        "band [pairs]": col(lambda c: c.naive_band.value),
        "band error [pairs]": col(lambda c: c.naive_band.error),
        "node [pairs]": col(lambda c: c.node.value),
        "node error [pairs]": col(lambda c: c.node.error),
        "parent end [pairs]": col(lambda c: c.parent_end.value),
        "parent end error [pairs]": col(lambda c: c.parent_end.error),
        "rating": np.array([c.rating for c in rows], dtype=object),
    }
