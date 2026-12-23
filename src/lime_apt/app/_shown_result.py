"""Which dataset the result on display was computed on, and whether it may be exported (issue #137).

A view shows the result of a computation on its dataset. Two things could break the link between
what a plot shows and what an export of it says: a view given another dataset (`set_dataset`)
that still showed the previous dataset's result until the new one arrived, and a computation that
failed and left the result before it on display, under the error banner. "Export plot…", "Export
data…" and a table's export then wrote the old result with the metadata of the new dataset or of
the new settings.

Two measures, one per view and one central:

- Every view removes its result from the display when it gets another dataset and when its
  computation fails (each view knows its own plots, tables and markers). After a failure only the
  banner is left; nothing older comes back.
- The result carries its dataset, and the export checks it (`export_refusal`, called by
  `ExportablePlot.busy_reason` and `open_table_export`). A view notes the dataset of the result it
  shows with `result_shown`; the dataset is that of the worker the result came from
  (`BusyThread` takes it from its view when it starts, `computed_on`), not the view's dataset at
  the time of display, so a late result of a previous dataset is not taken for one of the new.
  The export is refused while the banner of the computation stands, and whenever the noted
  dataset is not the view's dataset (by identity, not by name) -- also for a view that would
  forget to clear its display, and for one that never noted a result (nothing to export).

The "holder" of a result is the view, or a panel of it with a computation and a banner of its own
(the multiplicity view's "Events split across pulses", the Saxey view's "Decay channels"):
`register_plot(..., result_holder=panel)`. The dataset is always the view's (`_dataset`). A view
without a `_dataset` attribute (the meta analysis, which is not a view of one dataset) is not
checked here.

No analysis logic here (see "Code conventions" in CONTRIBUTING.md).
"""

from __future__ import annotations

import weakref

FAILED_TEXT = "The last computation failed; there is no result for this dataset to export."
NO_RESULT_TEXT = "The plot shows no result of this dataset."
# The texts that say there is nothing to export, as opposed to a result that is still coming.
REFUSAL_TEXTS = (FAILED_TEXT, NO_RESULT_TEXT)

_KEY = "_lime_result_dataset"  # in the holder's __dict__: a weak reference to the dataset, or None
_NO_DATASET = object()


def dataset_of_owner(obj) -> object:
    """The dataset of the first of `obj`'s Qt parents that has one (`_dataset`), or None: what a
    worker computes on when it starts (`BusyThread.start`)."""
    parent = obj.parent() if hasattr(obj, "parent") else None
    while parent is not None:
        dataset = vars(parent).get("_dataset", _NO_DATASET) if hasattr(parent, "__dict__") else _NO_DATASET
        if dataset is not _NO_DATASET:
            return dataset
        parent = parent.parent() if hasattr(parent, "parent") else None
    return None


def _reference(dataset):
    try:
        return weakref.ref(dataset)
    except TypeError:  # a stand-in without weak references (tests): held as it is
        return lambda: dataset


def result_shown(holder, dataset=_NO_DATASET) -> None:
    """`holder` now shows a result computed on `dataset`. Without `dataset`: the dataset of the
    worker whose signal is being handled (`computed_on`), else the holder's own `_dataset`."""
    if dataset is _NO_DATASET:
        sender = holder.sender() if hasattr(holder, "sender") else None
        dataset = getattr(sender, "computed_on", _NO_DATASET)
        if dataset is _NO_DATASET:
            dataset = getattr(holder, "_dataset", None)
    holder.__dict__[_KEY] = None if dataset is None else _reference(dataset)


def result_cleared(holder) -> None:
    """`holder` shows no result any more (another dataset, a failure)."""
    holder.__dict__[_KEY] = None


def shown_dataset(holder):
    """The dataset of the result `holder` shows, or None."""
    reference = holder.__dict__.get(_KEY)
    return reference() if reference is not None else None


def shows_result_of_its_dataset(holder, owner=None) -> bool:
    """Whether `holder` shows a result of the dataset of `owner` (default: of itself)."""
    owner = holder if owner is None else owner
    dataset = getattr(owner, "_dataset", None)
    return dataset is not None and shown_dataset(holder) is dataset


def export_refusal(owner, holder=None) -> str | None:
    """Why the result `holder` (default: `owner`) shows must not be exported as one of `owner`'s
    dataset: its computation failed (`FAILED_TEXT`), or it is not a result of that dataset
    (`NO_RESULT_TEXT`); None if it may."""
    holder = owner if holder is None else holder
    dataset = getattr(owner, "_dataset", _NO_DATASET)
    if dataset is _NO_DATASET:
        return None  # not a view of a dataset (the meta analysis: its banner reports wrong input)
    banner = getattr(holder, "_error_banner", None)
    if banner is not None and not banner.isHidden():
        return FAILED_TEXT
    if dataset is None:
        return None  # no dataset yet: nothing of another one on display
    if shown_dataset(holder) is not dataset:
        return NO_RESULT_TEXT
    return None
