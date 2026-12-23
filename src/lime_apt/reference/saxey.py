"""Reference: the Saxey correlation histogram and its significance over the control.

Tab "Saxey correlation". Fast version: `lime_apt.analysis.correlation.saxey_histogram` and
`saxey_correlation_significance`. Method: docs/user_guide.md#saxey-normalized and docs/user_guide.md#saxey-significance.

Every pair of ions of one event is one point (m1, m2) of mass-to-charge against mass-to-charge.
A molecular ion that breaks up in flight leaves a track in this diagram.
"""

import numpy as np

from lime_apt.reference.pairs import mixed_pairs


def mass_bin(mass, mass_range, n_bins):
    """Bin number of every mass on an axis of `n_bins` equal bins, and whether it is on the axis.

    bin = floor((mass - lowest) * n_bins / (highest - lowest)); the upper end is excluded.
    """
    lowest, highest = mass_range
    on_axis = (mass >= lowest) & (mass < highest)
    return ((mass - lowest) * (n_bins / (highest - lowest))).astype(int), on_axis


def saxey_histogram(m_n, i, j, bin_width=0.1, mass_range=(0.0, 500.0)):
    """Counts of the pairs `(i, j)` over (m1, m2), each pair entered both ways round.

    Which ion of a pair is called the first is arbitrary, so the diagram is made symmetric:
    counts[a, b] = pairs with (m_i, m_j) in (a, b)  +  pairs with (m_j, m_i) in (a, b).
    """
    n_bins = round((mass_range[1] - mass_range[0]) / bin_width)
    edges = np.linspace(mass_range[0], mass_range[1], n_bins + 1)
    bin_i, i_on_axis = mass_bin(np.asarray(m_n, dtype=float)[i], mass_range, n_bins)
    bin_j, j_on_axis = mass_bin(np.asarray(m_n, dtype=float)[j], mass_range, n_bins)
    both = i_on_axis & j_on_axis
    one_way = np.zeros((n_bins, n_bins))
    np.add.at(one_way, (bin_i[both], bin_j[both]), 1)
    return {"counts": one_way + one_way.T, "edges": edges}


def saxey_correlation_significance(m_n, event, i, j, bin_width=1.0, mass_range=(0.0, 500.0), window=100, mixes=10, seed=0):
    """How far the real diagram lies above or below the event-mixing control, in standard deviations.

    scale        = real pairs / control pairs                    (1 / mixes)
    expected     = scale * control                               counts without any correlation
    excess       = real - expected
    variance     = expected + scale**2 * control                 Poisson noise of real and control
                 = scale * (1 + scale) * control
    significance = excess / sqrt(variance)                       (methods 5.2)
    """
    used, n_without_partner, control = mixed_pairs(event, i, window, mixes, seed)
    real = saxey_histogram(m_n, i[used], j[used], bin_width, mass_range)
    control_counts = sum(saxey_histogram(m_n, a, b, bin_width, mass_range)["counts"] for a, b in control)

    n_real = np.count_nonzero(used)
    n_control = sum(a.size for a, _ in control)
    scale = n_real / n_control if n_control else 0.0
    expected = scale * control_counts
    excess = real["counts"] - expected
    # A bin with real pairs but an empty control would divide by zero: the control counts at
    # least 1 in the variance, and only there.
    variance = scale * (1.0 + scale) * np.maximum(control_counts, 1.0)
    significance = np.full(excess.shape, np.nan)  # bins empty in both diagrams stay NaN
    filled = ((real["counts"] > 0) | (control_counts > 0)) & (variance > 0)
    significance[filled] = excess[filled] / np.sqrt(variance[filled])
    return {
        "edges": real["edges"],
        "real_hist": real["counts"],
        "control_hist": control_counts,
        "excess": excess,
        "significance": significance,
        "n_events_without_partner": n_without_partner,
        "n_pairs_excluded": i.size - n_real,
    }
