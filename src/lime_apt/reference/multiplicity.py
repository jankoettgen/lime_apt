"""Reference: multiplicity statistics, PME and its correction for the detection efficiency.

Tab "Multiplicity statistics". Fast version: `lime_apt.analysis.multiplicity`:
`multiplicity_statistics`, `multiplicity_statistics_ranged_only`, `multiplicity_statistics_reranged`
and `correct_multiplicity_for_efficiency`.
Method: docs/user_guide.md#multiplicity-variants (three PME definitions),
docs/user_guide.md#multiplicity-efficiency-correction (efficiency) and docs/user_guide.md#multiplicity-errors (errors).

`mult` is, per ion, the number of ions of its event; `event` the event number per ion.
"""

from math import comb

import numpy as np

from lime_apt.reference.event_errors import ratio_over_events


def multiplicity_statistics(mult, event):
    """How many ions and how many events have multiplicity 1, 2, 3, ..., and the PME.

    PME = ions of multiple events / all ions                       (methods 3.1)
    Errors over events (methods 4.4): an event of m ions adds m ions at once, so the ion count
    of a multiplicity has the error sqrt(sum over its events of m**2), not sqrt(ions).
    """
    mult, event = np.asarray(mult), np.asarray(event)
    events, first_ion, ions_in_event = np.unique(event, return_index=True, return_counts=True)
    event_mult = mult[first_ion]
    multiplicities = np.unique(mult)
    of_multiplicity = [event_mult == m for m in multiplicities]
    ion_counts = np.array([np.count_nonzero(mult == m) for m in multiplicities])
    event_counts = np.array([np.count_nonzero(these) for these in of_multiplicity])
    _pme, pme_err = ratio_over_events(event, mult > 1)
    return {
        "multiplicities": multiplicities,
        "n_ions": mult.size,
        "n_events": events.size,
        "ion_counts": ion_counts,
        "ion_counts_err": np.sqrt([np.sum(ions_in_event[these].astype(float) ** 2) for these in of_multiplicity]),
        "ion_fraction": ion_counts / mult.size,
        "event_counts": event_counts,
        "event_counts_err": np.sqrt(event_counts),
        "event_fraction": event_counts / events.size,
        "pme": np.count_nonzero(mult > 1) / mult.size,
        "pme_err": pme_err[0],
    }


def multiplicity_statistics_ranged_only(mult, event, species_index):
    """The same over the ranged ions only; each keeps the multiplicity of its whole event.

    `species_index` is -1 for an ion outside every range.
    """
    ranged = species_index >= 0
    return multiplicity_statistics(mult[ranged], event[ranged])


def multiplicity_statistics_reranged(mult, event, species_index):
    """The same with the multiplicity counted anew: the number of ranged ions of the event."""
    ranged = species_index >= 0
    ranged_ions_in_event = np.bincount(event[ranged], minlength=event.max() + 1)
    return multiplicity_statistics(ranged_ions_in_event[event[ranged]], event[ranged])


def response_matrix(n_max, efficiency):
    """R[k, n]: probability that k of the n ions of an event are detected (rows and columns 1..n_max).

    R[k, n] = binom(n, k) * efficiency**k * (1 - efficiency)**(n - k)        (methods 3.4)
    """
    matrix = np.zeros((n_max, n_max))
    for n in range(1, n_max + 1):
        for k in range(1, n + 1):
            matrix[k - 1, n - 1] = comb(n, k) * efficiency**k * (1.0 - efficiency) ** (n - k)
    return matrix


def pme_of_event_counts(event_counts):
    """PME of a distribution `event_counts[n - 1]` = events with n ions: sum over n > 1 of n * events / ions."""
    n = np.arange(1, event_counts.size + 1)
    ions = n * event_counts
    return ions[n > 1].sum() / ions.sum()


def correct_multiplicity_for_efficiency(multiplicities, observed_event_counts, efficiency, efficiency_err=0.0):
    """The event counts before detection, from the observed ones, and the PME they give.

    observed = R @ true, so true = R**-1 @ observed (methods 3.4). Two errors of the corrected PME:
    from the efficiency (half the difference between efficiency + and - its error), and from the
    number of observed events (the gradient of the PME with respect to the observed counts,
    with multinomial counts; methods 4.4). They are added in quadrature.

    Error of each corrected count: the observed counts N are independent with variance N (Poisson),
    and true = R**-1 @ N is linear in them, so the covariance of the corrected counts is
    R**-1 @ diag(N) @ R**-1.T (methods 3.4). Its diagonal is the variance of each count. This is
    the counting noise only, not the distortion a step in the observed distribution causes.
    """
    n_max = int(np.max(multiplicities))
    observed = np.zeros(n_max)
    observed[np.asarray(multiplicities) - 1] = observed_event_counts

    def true_counts(eps):
        return np.linalg.solve(response_matrix(n_max, eps), observed)

    true = true_counts(efficiency)
    inverse = np.linalg.inv(response_matrix(n_max, efficiency))
    covariance = inverse @ np.diag(observed) @ inverse.T
    pme = pme_of_event_counts(true)
    pme_err_efficiency = 0.0
    if efficiency_err > 0:
        lowest = max(efficiency - efficiency_err, np.nextafter(0.0, 1.0))
        highest = min(efficiency + efficiency_err, 1.0)
        pme_err_efficiency = abs(pme_of_event_counts(true_counts(highest)) - pme_of_event_counts(true_counts(lowest))) / 2.0

    n = np.arange(1, n_max + 1)
    n_events = observed.sum()
    d_pme_d_true = n * ((n > 1) - pme) / np.sum(n * true)
    d_pme_d_observed = np.linalg.solve(response_matrix(n_max, efficiency).T, d_pme_d_true)
    pme_err_statistical = np.sqrt(n_events / (n_events - 1) * np.sum(observed * d_pme_d_observed**2))
    return {
        "multiplicities": n,
        "event_counts": true,
        "event_counts_err": np.sqrt(np.diag(covariance)),
        "pme": pme,
        "pme_err": np.hypot(pme_err_efficiency, pme_err_statistical),
        "pme_err_efficiency": pme_err_efficiency,
        "pme_err_statistical": pme_err_statistical,
    }
