"""Mass spectrum and pulse-timing statistics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lime_apt.core.events import first_ions


@dataclass
class MassSpectrum:
    """1D mass-to-charge histogram with Poisson errors.

    `edges` has one more element than `counts`/`counts_err`, as usual for
    histogram bin edges. `counts_err` is the Poisson error `sqrt(counts)`.
    """

    edges: np.ndarray
    counts: np.ndarray
    counts_err: np.ndarray


def mass_spectrum(
    m_n: np.ndarray,
    bin_width: float,
    mass_range: tuple[float, float],
    mult: np.ndarray | None = None,
    min_mult: int | None = None,
    max_mult: int | None = None,
) -> MassSpectrum:
    """1D mass-to-charge histogram, optionally restricted to a multiplicity or range.

    `m_n` is the per-ion mass-to-charge array; `bin_width` and `mass_range`
    apply to it directly (no symmetrization, unlike
    `lime_apt.analysis.correlation.saxey_histogram`).

    If `min_mult` and/or `max_mult` is given, only ions with
    `min_mult <= mult <= max_mult` (either bound optional, both inclusive)
    are counted; `mult` (the per-ion multiplicity array) is then required.
    This is what lets mass spectra of different multiplicities be compared
    against each other.
    """
    m_n = np.asarray(m_n)

    if min_mult is not None or max_mult is not None:
        if mult is None:
            raise ValueError("mult is required when filtering by multiplicity")
        mult = np.asarray(mult)
        selected = np.ones(m_n.shape, dtype=bool)
        if min_mult is not None:
            selected &= mult >= min_mult
        if max_mult is not None:
            selected &= mult <= max_mult
        m_n = m_n[selected]

    lo, hi = mass_range
    n_bins = round((hi - lo) / bin_width)
    edges = np.linspace(lo, hi, n_bins + 1)

    counts, _ = np.histogram(m_n, bins=edges)
    counts_err = np.sqrt(counts)

    return MassSpectrum(edges=edges, counts=counts, counts_err=counts_err)


@dataclass
class PulseStatistics:
    """Distribution of pulses between consecutive events, and the mean ion detection rate.

    `pulse_gaps[k]` is `pslep` for the `k`-th event in event order — the
    number of pulses since the previous event, i.e. how many pulses
    (including ones that produced no detected ion at all) elapsed between
    one event and the next. Corresponds to EPOSA's `plot 'PulseHistogram'`
    and `plot 'NullsCurve'` (legacy MATLAB application): `pulse_gaps` is the
    distribution `PulseHistogram` plots;
    `mean_ions_per_pulse` is the detection rate `NullsCurve` tracks over
    time, condensed here into a single dataset-wide mean.

    `total_pulses` (the sum of `pulse_gaps`) is the number of pulses that
    elapsed over the whole acquisition, detected ion or not; dividing
    `n_ions` by it gives `mean_ions_per_pulse`, the mean detection rate in
    ions per pulse (not events per pulse — a multiple event counts all of
    its ions).

    `mean_ions_per_pulse` is the detection rate of *this measurement* — set
    by the operator through standing voltage and pulse rate/fraction to
    hit a target evaporation rate — not the detection efficiency of the
    instrument (see CONTRIBUTING.md, "Code conventions": that is a fixed
    property of the detector, e.g. 0.80 for a LEAP 5000 XS, unrelated to
    how many ions per pulse this particular run happened to evaporate).
    Don't conflate the two.
    """

    pulse_gaps: np.ndarray
    n_events: int
    n_ions: int
    total_pulses: int
    mean_ions_per_pulse: float


def pulse_statistics(
    pslep: np.ndarray, mult: np.ndarray, event: np.ndarray
) -> PulseStatistics:
    """Per-event pulse gaps and the resulting mean ion detection rate.

    `pslep`/`mult`/`event` are the full per-ion arrays (CONTRIBUTING.md, "Code conventions"); `mult` is accepted for a consistent
    signature with the rest of this module and to make `n_ions` explicit
    from the caller's own arrays, but only `pslep` and `event` are used —
    the per-event `pslep` value doesn't depend on multiplicity itself.
    """
    pslep = np.asarray(pslep)
    mult = np.asarray(mult)
    event = np.asarray(event)
    if not (pslep.size == mult.size == event.size):
        raise ValueError("pslep, mult and event must have the same length")

    # Not `np.unique(event, return_index=True)`, which sorted int64 copies of every ion (2 GiB
    # for 65 million ions); the same indices, from where `event` changes (issue #51).
    first_of_event = first_ions(event)
    pulse_gaps = pslep[first_of_event]

    n_events = first_of_event.size
    n_ions = pslep.size
    total_pulses = int(pulse_gaps.sum())
    mean_ions_per_pulse = n_ions / total_pulses if total_pulses > 0 else float("nan")

    return PulseStatistics(
        pulse_gaps=pulse_gaps,
        n_events=n_events,
        n_ions=n_ions,
        total_pulses=total_pulses,
        mean_ions_per_pulse=mean_ions_per_pulse,
    )
