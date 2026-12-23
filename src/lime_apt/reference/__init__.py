"""Reference implementations: every analysis behind a tab once more, written to be read.

One file per analysis, NumPy only, the whole dataset at once: no blocks, no cache, no threads,
no cancelling. The application does not use them. `tests/test_reference.py` holds each one
against the fast version in `lime_apt.analysis`, so what is read here is what the tab computes.
`docs/code_map.md` says which file belongs to which tab.
"""

from lime_apt.reference import (
    coevaporation,
    composition,
    correlation_histogram,
    dead_time,
    event_errors,
    field,
    interface,
    mass_spectrum,
    multiplicity,
    pair_correlation,
    pairs,
    pme_volume,
    pulse_statistics,
    ranging,
    saxey,
    split_events,
    succession,
)

__all__ = [
    "coevaporation",
    "composition",
    "correlation_histogram",
    "dead_time",
    "event_errors",
    "field",
    "interface",
    "mass_spectrum",
    "multiplicity",
    "pair_correlation",
    "pairs",
    "pme_volume",
    "pulse_statistics",
    "ranging",
    "saxey",
    "split_events",
    "succession",
]
