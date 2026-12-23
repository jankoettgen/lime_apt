"""Reference: pair correlation g(r) on the detector, and multiples against successive singles.

Tab "Pair correlation g(r)". Fast version: `lime_apt.analysis.detector.pair_correlation` (mode 1)
and `multiples_vs_successive_singles` (mode 2). Method: docs/user_guide.md#pair-correlation-method.

Do the ions of one event land closer together on the detector than unrelated ions do?
"""

import numpy as np

from lime_apt.reference.pairs import mixed_pairs


def detector_distance(det_x, det_y, a, b):
    """Distance in mm between the hit positions of the ions `a` and `b`."""
    return np.hypot(det_x[a] - det_x[b], det_y[a] - det_y[b])


def pairs_of_multiplicity(event, i, j, multiplicity_range):
    """The pairs whose event has between `lowest` and `highest` ions (both included)."""
    lowest, highest = multiplicity_range
    pair_multiplicity = np.bincount(event)[event[i]]
    keep = (pair_multiplicity >= lowest) & (pair_multiplicity <= highest)
    return i[keep], j[keep]


def pair_correlation(det_x, det_y, event, i, j, bins, window=100, seed=0, mixes=10, multiplicity_range=None):
    """Mode 1: distances of the real pairs `(i, j)` divided by those of the event-mixing control.

    g(r)   = (real(r) / N_real) / (control(r) / N_control)     both distributions as fractions
    g_err  = g * sqrt(1 / real(r) + 1 / control(r))            Poisson error of both counts
    g = 1: the ions of an event lie like ions of neighboring events. g > 1: closer together.
    """
    if multiplicity_range is not None:
        i, j = pairs_of_multiplicity(event, i, j, multiplicity_range)
    used, n_without_partner, control = mixed_pairs(event, i, window, mixes, seed)

    real_distance = detector_distance(det_x, det_y, i[used], j[used])
    real_hist, bin_edges = np.histogram(real_distance, bins=bins)
    control_hist = np.zeros_like(real_hist)
    for a, b in control:
        control_hist += np.histogram(detector_distance(det_x, det_y, a, b), bins=bin_edges)[0]

    with np.errstate(divide="ignore", invalid="ignore"):
        g = (real_hist * control_hist.sum()) / (control_hist * real_hist.sum())
        g[control_hist == 0] = np.nan  # no control pairs in the bin: no ratio
        g_err = g * np.sqrt(1.0 / real_hist + 1.0 / control_hist)
    return {
        "bin_edges": bin_edges,
        "g": g,
        "g_err": g_err,
        "real_hist": real_hist,
        "control_hist": control_hist,
        "n_events_without_partner": n_without_partner,
        "n_pairs_excluded": i.size - np.count_nonzero(used),
    }


def successive_single_pairs(event, raw_pslep, max_pulse_gap):
    """The ions of two single events that follow each other at most `max_pulse_gap` pulses apart.

    `raw_pslep` on the first ion of an event counts the pulses since the event before it; events
    in directly consecutive pulses have 1.
    """
    event_size = np.bincount(event)
    first_ion = np.cumsum(event_size) - event_size
    single = event_size == 1
    close = raw_pslep[first_ion[1:]] <= max_pulse_gap  # gap between an event and the one before
    earlier = np.flatnonzero(single[:-1] & single[1:] & close)
    return first_ion[earlier], first_ion[earlier + 1]


def multiples_vs_successive_singles(det_x, det_y, event, raw_pslep, i, j, bins, max_pulse_gap, multiplicity_range=None):
    """Mode 2: the distances within multiple events next to those between successive single hits.

    density(r) = count(r) / (pairs in all bins * bin width): each curve has area 1, so only the shapes
    are compared. Two single hits of different pulses never flew together.
    """
    if multiplicity_range is not None:
        i, j = pairs_of_multiplicity(event, i, j, multiplicity_range)
    a, b = successive_single_pairs(event, raw_pslep, max_pulse_gap)

    multiple_hist, bin_edges = np.histogram(detector_distance(det_x, det_y, i, j), bins=bins)
    single_hist = np.histogram(detector_distance(det_x, det_y, a, b), bins=bin_edges)[0]
    width = np.diff(bin_edges)
    nothing = np.full(width.size, np.nan)
    return {
        "bin_edges": bin_edges,
        "multiple_density": multiple_hist / (multiple_hist.sum() * width) if multiple_hist.sum() else nothing,
        "single_density": single_hist / (single_hist.sum() * width) if single_hist.sum() else nothing,
        "n_multiple_pairs": i.size,
        "n_single_pairs": a.size,
    }
