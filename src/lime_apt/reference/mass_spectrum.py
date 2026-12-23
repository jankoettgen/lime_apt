"""Reference: the mass spectrum.

Tab "Mass spectrum". Fast version: `lime_apt.analysis.spectrum.mass_spectrum`.
Method: none needed, it is a histogram; the ranges drawn over it come from the range file.
"""

import numpy as np


def mass_spectrum(m_n, bin_width, mass_range, mult=None, min_mult=None, max_mult=None):
    """Counts of the ions over mass-to-charge (Da), with their Poisson error sqrt(counts).

    `min_mult` / `max_mult` keep only ions of events with that many ions (`mult` per ion).
    """
    m_n = np.asarray(m_n)
    if min_mult is not None:
        m_n, mult = m_n[mult >= min_mult], mult[mult >= min_mult]
    if max_mult is not None:
        m_n = m_n[mult <= max_mult]
    lowest, highest = mass_range
    n_bins = round((highest - lowest) / bin_width)
    counts, edges = np.histogram(m_n, bins=np.linspace(lowest, highest, n_bins + 1))
    return {"edges": edges, "counts": counts, "counts_err": np.sqrt(counts)}
