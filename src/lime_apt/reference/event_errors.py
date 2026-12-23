"""Reference: a fraction and its statistical error, taken over events.

Not a tab of its own. Every fraction the tabs show (PME, local PME, PMI, a species or atom share)
is a ratio of two sums over ions, and each gets its error here.
Fast version: `lime_apt.analysis.event_ratio.ratio_over_events`.
Method: docs/user_guide.md#statistics-procedures, docs/user_guide.md#multiplicity-errors and docs/user_guide.md#statistics-local.

The ions of one multiple event are not independent, so the binomial error over ions is too
small. The independent unit is the event.
"""

import numpy as np


def ratio_over_events(event, numerator, denominator=None, bin_index=None, n_bins=1):
    """Per bin the ratio p = sum(numerator) / sum(denominator) over the ions, and its error.

    With Z_e and N_e the sums of numerator and denominator over the ions of event e in the bin,
    and n the number of events with an ion in the bin:

        p      = sum_e Z_e / sum_e N_e
        Var(p) = n / (n - 1) * sum_e (Z_e - p N_e)**2 / (sum_e N_e)**2        (methods 4.2)

    `denominator` defaults to 1 per ion (a fraction of ions), `bin_index` to one bin for all;
    ions with a negative `bin_index` belong to no bin. Returns `(ratio, ratio_err)`.
    """
    event = np.asarray(event)
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.ones(event.size) if denominator is None else np.asarray(denominator, dtype=float)
    bin_index = np.zeros(event.size, dtype=int) if bin_index is None else np.asarray(bin_index)
    counts = (numerator != 0) | (denominator != 0)  # an ion that adds nothing does not make its event count

    ratio = np.full(n_bins, np.nan)
    ratio_err = np.full(n_bins, np.nan)
    for b in np.unique(bin_index[(bin_index >= 0) & counts]):
        in_bin = (bin_index == b) & counts
        events, event_number = np.unique(event[in_bin], return_inverse=True)
        z_e = np.bincount(event_number, weights=numerator[in_bin])
        n_e = np.bincount(event_number, weights=denominator[in_bin])
        if n_e.sum() > 0:
            p = z_e.sum() / n_e.sum()
            ratio[b] = p
            n = events.size
            if n >= 2:
                ratio_err[b] = np.sqrt(n / (n - 1.0) * np.sum((z_e - p * n_e) ** 2) / n_e.sum() ** 2)
    return ratio, ratio_err


def bin_of(values, edges):
    """Bin number of every value as `np.histogram(values, edges)` counts it; -1 outside the edges.

    Bins are closed on the left and open on the right, except the last, which includes its right edge.
    """
    values = np.asarray(values)
    index = np.searchsorted(edges, values, side="right") - 1
    index[values == edges[-1]] = len(edges) - 2
    index[(index < 0) | (index > len(edges) - 2) | ~np.isfinite(values)] = -1
    return index
