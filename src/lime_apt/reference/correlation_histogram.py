"""Reference: 2D histogram of two per-ion quantities, and PME over one quantity.

Tab "Correlations". Fast version: `lime_apt.analysis.correlation.correlation_histogram`
with the quantities of `epos_correlation_fields`, and
`lime_apt.analysis.multiplicity.multiplicity_profile_by_field` for the PME profile.
Method: docs/user_guide.md#pulse-statistics-pslep (pslep) and docs/user_guide.md#statistics-local (error of a
local fraction).
"""

import numpy as np

from lime_apt.reference.event_errors import bin_of, ratio_over_events


def pulse_gap_per_ion(pslep, ipp):
    """The pulse gap of its event for every ion.

    The file holds `pslep` and `ipp` (ions per pulse) on the first ion of an event only; later
    ions have 0, which is "not written", not "gap 0". Each first-ion value is repeated for all
    ions of its event.
    """
    is_first_ion = ipp > 0
    return np.repeat(pslep[is_first_ion], ipp[is_first_ion])


def detector_radius(det_x, det_y):
    """Distance of every hit from the detector center (mm)."""
    return np.hypot(det_x, det_y)


def axis_bin(values, value_range, n_bins):
    """Bin number on an axis of `n_bins` equal bins, and whether the value is on the axis.

    bin = floor((value - lowest) * n_bins / (highest - lowest)); the upper end is excluded.
    """
    lowest, highest = value_range
    values = np.asarray(values, dtype=float)
    on_axis = (values >= lowest) & (values < highest)
    return ((values - lowest) * (n_bins / (highest - lowest))).astype(int), on_axis


def correlation_histogram(a, b, bins_a, range_a, bins_b, range_b):
    """Counts of the ions over the quantities `a` and `b`; counts[k, l]: a in bin k, b in bin l."""
    bin_a, a_on_axis = axis_bin(a, range_a, bins_a)
    bin_b, b_on_axis = axis_bin(b, range_b, bins_b)
    both = a_on_axis & b_on_axis
    counts = np.zeros((bins_a, bins_b))
    np.add.at(counts, (bin_a[both], bin_b[both]), 1)
    return {
        "a_edges": np.linspace(range_a[0], range_a[1], bins_a + 1),
        "b_edges": np.linspace(range_b[0], range_b[1], bins_b + 1),
        "counts": counts,
    }


def multiplicity_profile_by_field(field, mult, event, n_bins):
    """PME over a per-ion quantity: per bin, the fraction of ions that belong to a multiple event.

    fraction = ions with mult > 1 in the bin / ions in the bin; error over events (methods 4.5).
    The bins are `n_bins` equal ones from the smallest to the largest value.
    """
    field = np.asarray(field)
    lowest, highest = float(field.min()), float(field.max())
    if highest <= lowest:
        highest = lowest + 1.0
    edges = np.linspace(lowest, highest, n_bins + 1)
    n_ions = np.histogram(field, bins=edges)[0]
    n_multiple = np.histogram(field[mult > 1], bins=edges)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = n_multiple / n_ions
    _, fraction_err = ratio_over_events(event, mult > 1, bin_index=bin_of(field, edges), n_bins=n_bins)
    return {"edges": edges, "fraction": fraction, "n_ions": n_ions, "fraction_err": fraction_err}
