"""Reference: the electric field from a charge state ratio.

Tab "Field". Fast version: `lime_apt.analysis.field.field_map`, `field_projection_map` and
`charge_state_ratio`.
Method: docs/user_guide.md#field-method; Tegg, Stephenson, Cairney, Microsc. Microanal. 30 (2024) 466.

An element evaporates in two charge states, e.g. Al 2+ and Al 3+. The higher the field, the more
of the higher one. The ratio of the two counts gives the field through a fitted curve.

Not here: which ranges of the range file are which charge state (`lime_apt.analysis.charge_states`),
the background from sidebands (methods 13.5), the upper limit where the higher charge state has
no counts, and the options to count only single or only multiple events. The coefficients a and b
come from the table of Tegg et al. (`lime_apt.io.field_coefficients`).
"""

import numpy as np

from lime_apt.reference.event_errors import bin_of, ratio_over_events
from lime_apt.reference.pme_volume import cube_edges, projected
from lime_apt.reference.ranging import assign_species

CSR_MIN, CSR_MAX = 1e-4, 1e4  # the fitted curve holds for ratios in this range only


def field_from_csr(csr, a, b):
    """F = a * (1 - b / (CSR**0.3 + b + 0.256)) in V/nm        (Tegg et al., equation 14)"""
    return a * (1.0 - b / (csr**0.3 + b + 0.256))


def field_error_from_csr(csr, csr_err, a, b):
    """Error of the field: |dF/dCSR| * error of the ratio.

    dF/dCSR = a * b * 0.3 * CSR**-0.7 / (CSR**0.3 + b + 0.256)**2        (methods 13.2)
    """
    return a * b * 0.3 * csr**-0.7 / (csr**0.3 + b + 0.256) ** 2 * csr_err


def charge_state_ratio(m_n, event, range_lower, range_upper, high_ranges, low_ranges, a, b,
                       bin_index=None, n_bins=1, min_counts=0, min_numerator=1):  # fmt: skip
    """Charge state ratio and field per bin.

    `high_ranges` / `low_ranges` are the numbers of the ranges of the higher and the lower
    charge state. Per bin:

        CSR         = ions in the high ranges / ions in the low ranges        (equation 13)
        CSR error   = error of that ratio over events                          (methods 13.2)
        Poisson     = CSR * sqrt(1 / high + 1 / low)                           for comparison

    A bin gets a value when it has at least `min_counts` ions of the pair, at least
    `min_numerator` of the higher charge state and any of the lower.
    """
    every_range_its_own_species = np.arange(len(range_lower))
    range_of_ion = assign_species(m_n, range_lower, range_upper, every_range_its_own_species)
    is_high = np.isin(range_of_ion, high_ranges)
    is_low = np.isin(range_of_ion, low_ranges)
    if bin_index is None:
        bin_index = np.zeros(len(m_n), dtype=int)

    in_a_bin = bin_index >= 0
    high = np.bincount(bin_index[in_a_bin & is_high], minlength=n_bins).astype(float)
    low = np.bincount(bin_index[in_a_bin & is_low], minlength=n_bins).astype(float)
    csr, csr_err = ratio_over_events(event, is_high, is_low, bin_index, n_bins)

    valid = (high + low >= min_counts) & (low > 0) & (high >= min_numerator)
    with np.errstate(divide="ignore", invalid="ignore"):
        csr = np.where(valid, csr, np.nan)
        csr_err = np.where(valid, csr_err, np.nan)
        csr_err_poisson = csr * np.sqrt(1 / high + 1 / low)
        on_the_curve = (csr >= CSR_MIN) & (csr <= CSR_MAX)
        return {
            "high": high,
            "low": low,
            "valid": valid,
            "csr": csr,
            "csr_err": csr_err,
            "csr_err_poisson": csr_err_poisson,
            "log10_csr": np.log10(csr),
            "log10_csr_err": csr_err / (csr * np.log(10)),  # d log10(x) = dx / (x ln 10)
            "field": np.where(on_the_curve, field_from_csr(csr, a, b), np.nan),
            "field_err": np.where(on_the_curve, field_error_from_csr(csr, csr_err, a, b), np.nan),
        }


def detector_edges(values, bin_size):
    """Edges `bin_size` mm apart on multiples of it, from below the smallest to past the largest value."""
    first = np.floor(values.min() / bin_size) * bin_size
    count = max(int(np.ceil((values.max() - first) / bin_size)), 1)
    return first + bin_size * np.arange(count + 1)


def projection_field_map(m_n, event, x, y, z, range_lower, range_upper, high_ranges, low_ranges, a, b,
                         pixel_size, view, theta=0.0, min_counts=100, kept=None):  # fmt: skip
    """The same on the pixels of a projection of the reconstruction (methods, "Projections"):
    every ion of the measurement at its projected coordinates, pixels of `pixel_size` nm from the
    smallest coordinate of all ions (those of the PME map). `kept`, a boolean per ion, leaves the
    others out of every pixel (they still decide the grid). Values come back [horizontal, vertical].
    """
    h, v = projected(x, y, z, view, theta)
    h_edges, v_edges = cube_edges(h, pixel_size), cube_edges(v, pixel_size)
    shape = (h_edges.size - 1, v_edges.size - 1)
    bin_index = np.ravel_multi_index((bin_of(h, h_edges), bin_of(v, v_edges)), shape)
    if kept is not None:
        bin_index = np.where(kept, bin_index, -1)
    result = charge_state_ratio(
        m_n, event, range_lower, range_upper, high_ranges, low_ranges, a, b, bin_index, int(np.prod(shape)), min_counts
    )
    return {"h_edges": h_edges, "v_edges": v_edges} | {name: values.reshape(shape) for name, values in result.items()}


def field_map(m_n, event, det_x, det_y, range_lower, range_upper, high_ranges, low_ranges, a, b,
              detector_bin_size, sequence_bins=1, min_counts=100):  # fmt: skip
    """The same in bins of detector x, detector y and section of the measurement.

    A section is one of `sequence_bins` parts of the measurement with equally many events:
    section = floor((event - first event) * sequence_bins / events). The values come back
    with the shape [x bin, y bin, section].
    """
    x_edges = detector_edges(det_x.astype(float), detector_bin_size)
    y_edges = detector_edges(det_y.astype(float), detector_bin_size)
    n_events = int(event[-1]) - int(event[0]) + 1
    section = (event.astype(np.int64) - int(event[0])) * sequence_bins // n_events
    shape = (x_edges.size - 1, y_edges.size - 1, sequence_bins)
    bin_index = np.ravel_multi_index((bin_of(det_x.astype(float), x_edges), bin_of(det_y.astype(float), y_edges), section), shape)
    result = charge_state_ratio(
        m_n, event, range_lower, range_upper, high_ranges, low_ranges, a, b, bin_index, int(np.prod(shape)), min_counts
    )
    return {"x_edges": x_edges, "y_edges": y_edges} | {name: values.reshape(shape) for name, values in result.items()}
