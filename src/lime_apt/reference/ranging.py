"""Reference: which species an ion is, from its mass-to-charge and the range file.

Not a tab of its own; every tab that names species starts here.
Fast version: `lime_apt.io.rrng.assign_species(m_n, ranges, on_overlap="mark")`.

A range file lists ranges `lower..upper` (Da), each belonging to one species. A range is
half-open: its lower end belongs to it, its upper end does not. Where two ranges touch, the
boundary is therefore part of the upper one.
"""

import numpy as np

UNRANGED = -1  # in no range
AMBIGUOUS = -2  # in ranges of different species


def assign_species(m_n, range_lower, range_upper, range_species):
    """Species number of every ion; `UNRANGED` or `AMBIGUOUS` where the ranges do not decide it.

    An ion is in a range when lower <= m_n < upper. In several ranges of the same species it has
    that species; in ranges of different species it is ambiguous.
    """
    m_n = np.asarray(m_n)
    species = np.full(m_n.shape, UNRANGED)
    for lower, upper, this_species in zip(range_lower, range_upper, range_species, strict=True):
        inside = (m_n >= lower) & (m_n < upper)
        species[inside & (species != UNRANGED) & (species != this_species)] = AMBIGUOUS
        species[inside & (species == UNRANGED)] = this_species
    return species
