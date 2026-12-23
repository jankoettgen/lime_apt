"""Multiplicity statistics.

Observed multiplicity is the binomially thinned true distribution (see
CONTRIBUTING.md, "Code conventions"). Figures from this module are not
comparable across datasets recorded at different detection efficiency
without correction.

Three variants, answering three different questions, all in the same
`MultiplicityStatistics` shape. Worked example: one event produced 8 ions,
of which 3 are ranged (`species_index >= 0`) and 5 are not.

- `multiplicity_statistics`: the true (as-measured) multiplicity, over all
  ions. "How many ions did each evaporation event actually produce?" The
  example event contributes **8 ions of multiplicity 8** — all of them,
  regardless of ranging.
- `multiplicity_statistics_ranged_only`: the true multiplicity, unchanged,
  but the ion population is restricted to ranged ions. Events are **not**
  reclassified — an ion keeps the multiplicity of the event it actually
  came from, whether or not that ion itself ended up ranged. The example
  event contributes **3 ions of multiplicity 8**: fewer ions, same
  multiplicity value. "Among ions I can identify a species for, how are
  they distributed across true event sizes?" This is what EPOSA shows with
  "not assigned" deselected in the ion list.
- `multiplicity_statistics_reranged`: multiplicity *recomputed* from the
  ranged ions alone — an event's multiplicity here is how many of *its*
  ions are ranged, so events get reclassified into lower multiplicity
  classes (or dropped, if none of their ions are ranged). The example event
  contributes **3 ions of multiplicity 3**: both the ion count and the
  multiplicity value drop together. "How many ions does each event look
  like it produced, once only ranged ions are counted?" — meant as an
  approximation of the evaporation multiplicity with dissociation products
  removed, not a restriction of the true one; see that function's
  docstring for the biases this introduces and why it systematically
  differs from both of the above.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from lime_apt.analysis.composition import element_atoms, ranged_and_molecular
from lime_apt.analysis.event_ratio import (
    histogram_bin_index,
    ratio_over_event_blocks,
    ratio_over_events,
)
from lime_apt.analysis.interface import (
    Plane,
    _cube_edges_between,
    default_proxigram_edges,
    histogram_in_blocks,
    proxigram_blocks,
    proxigram_one_pass,
    signed_distance_to_plane,
)
from lime_apt.core.events import EVENT_BLOCK, first_ions_and_counts
from lime_apt.core.histogram import (
    count_histograms,
    count_volumes,
    extremes_in_blocks,
    extremes_of_blocks,
)
from lime_apt.core.projection import Projection


@dataclass
class MultiplicityStatistics:
    """Multiplicity statistics for one dataset.

    `multiplicities[i]` is the multiplicity value that `ion_counts[i]`,
    `event_counts[i]` and the corresponding fractions and errors describe.

    All errors are taken over events, the independent unit of a multiple-event
    measurement, not over ions: the ions of one event are correlated (that
    correlation is the whole point of the measurement), so a per-ion
    Poisson or binomial error is too small.

    - `event_counts_err` is Poisson, `sqrt(N_m)`.
    - `ion_counts_err` is the error of a sum over independent events,
      `sqrt(sum over events of multiplicity m of (ions of the event)^2)`;
      when every ion of an event is counted, that is `m * sqrt(N_m)`, not
      `sqrt(m * N_m)`.
    - `pme_err` is the linearized (delta-method) variance of PME as a ratio
      estimator over events (docs/user_guide.md#statistics-procedures): with `A_e`
      the ions of event `e` and `M_e` those of them in a multiple event,
      `Var = n_E / (n_E - 1) * sum_e (M_e - PME * A_e)^2 / (sum_e A_e)^2`.
      NaN for fewer than two events.

    The fractions carry no error of their own.
    """

    multiplicities: np.ndarray
    n_ions: int
    n_events: int

    ion_counts: np.ndarray
    ion_counts_err: np.ndarray
    ion_fraction: np.ndarray

    event_counts: np.ndarray
    event_counts_err: np.ndarray
    event_fraction: np.ndarray

    pme: float
    pme_err: float


def _distinct_values_and_counts(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exactly `np.unique(values, return_counts=True)`. For non-negative integers below 2**16
    (a multiplicity always is) counted with `np.bincount` in blocks instead of sorting a copy
    of all of them (issue #51); the values keep `values`' dtype, the counts are int64."""
    if values.dtype.kind in "ui" and values.size:
        lo = min(int(values[k : k + EVENT_BLOCK].min()) for k in range(0, values.size, EVENT_BLOCK))
        hi = max(int(values[k : k + EVENT_BLOCK].max()) for k in range(0, values.size, EVENT_BLOCK))
        if lo >= 0 and hi < 1 << 16:
            counts = np.zeros(hi + 1, dtype=np.intp)
            for k in range(0, values.size, EVENT_BLOCK):
                counts += np.bincount(values[k : k + EVENT_BLOCK].astype(np.intp), minlength=hi + 1)
            present = np.flatnonzero(counts)
            return present.astype(values.dtype), counts[present]
    return np.unique(values, return_counts=True)


def multiplicity_statistics(
    mult: np.ndarray, event: np.ndarray
) -> MultiplicityStatistics:
    """Compute ion- and event-based multiplicity distributions from `mult` and `event`.

    `mult` and `event` are the per-ion arrays produced by the pattern in
    CONTRIBUTING.md ("Code conventions"): `mult[i]` is the multiplicity of
    the event that ion `i` belongs to, `event[i]` its event index.

    PME (probability of multiple events) is the fraction of
    ions that belong to a multiple event (multiplicity > 1) out of all ions
    — not the fraction of events that are multiple. See
    `MultiplicityStatistics` for how the errors are taken over events.
    """
    mult = np.asarray(mult)
    event = np.asarray(event)
    if mult.size != event.size:
        raise ValueError("mult and event must have the same length")

    n_ions = mult.size

    multiplicities, ion_counts = _distinct_values_and_counts(mult)
    ion_fraction = ion_counts / n_ions

    first_of_event, ions_per_event = first_ions_and_counts(event)
    event_mult = mult[first_of_event]
    n_events = first_of_event.size
    # A variant may count only some ions of an event (`multiplicity_statistics_ranged_only`),
    # so the ions per event are counted, not taken to be the multiplicity.
    ions_per_event = ions_per_event.astype(np.float64)
    ion_counts_err = np.sqrt(
        np.bincount(
            np.searchsorted(multiplicities, event_mult),
            weights=ions_per_event**2,
            minlength=multiplicities.size,
        )
    )

    event_multiplicities, event_counts = _distinct_values_and_counts(event_mult)
    assert np.array_equal(event_multiplicities, multiplicities), (
        "mult/event inconsistent: distinct multiplicities differ between "
        "the ion view and the event view"
    )
    event_counts_err = np.sqrt(event_counts)
    event_fraction = event_counts / n_events

    n_multi_ions = int(np.sum(mult > 1))
    pme = n_multi_ions / n_ions
    pme_err = float(ratio_over_events(event, mult > 1).ratio_err[0])

    return MultiplicityStatistics(
        multiplicities=multiplicities,
        n_ions=n_ions,
        n_events=n_events,
        ion_counts=ion_counts,
        ion_counts_err=ion_counts_err,
        ion_fraction=ion_fraction,
        event_counts=event_counts,
        event_counts_err=event_counts_err,
        event_fraction=event_fraction,
        pme=pme,
        pme_err=pme_err,
    )


def multiplicity_statistics_ranged_only(
    mult: np.ndarray, event: np.ndarray, species_index: np.ndarray
) -> MultiplicityStatistics:
    """True multiplicity distribution, restricted to ranged ions, in the same format as `multiplicity_statistics`.

    `species_index` is per-ion, as returned by
    `lime_apt.io.rrng.assign_species` (-1 unranged, -2 ambiguous, else a
    valid species index). Only ions with `species_index >= 0` are counted —
    but each surviving ion keeps its true, original multiplicity (`mult[i]`,
    the size of the event it actually came from). Unlike
    `multiplicity_statistics_reranged`, events are never reclassified into a
    lower multiplicity here: an event's multiplicity is either its true
    value (if any of its ions survive the ranged filter) or the event
    doesn't appear at all (if none do) — it is never counted as some
    smaller multiplicity in between. This is the population restriction
    EPOSA applies when "not assigned" is deselected in the ion list: same
    event sizes, smaller ion population.

    Because the population, not the classification, changes, this *is*
    directly comparable to `multiplicity_statistics` restricted to the same
    ions — it just answers "what does the true multiplicity distribution
    look like, restricted to identifiable ions?" instead of guessing at
    multiplicity from ranged ions alone. See `multiplicity_statistics_reranged`
    for the latter and why the two disagree.
    """
    mult = np.asarray(mult)
    event = np.asarray(event)
    species_index = np.asarray(species_index)
    if not (mult.size == event.size == species_index.size):
        raise ValueError("mult, event and species_index must have the same length")

    ranged = species_index >= 0
    return multiplicity_statistics(mult[ranged], event[ranged])


def multiplicity_statistics_reranged(
    mult: np.ndarray, event: np.ndarray, species_index: np.ndarray
) -> MultiplicityStatistics:
    """Multiplicity distribution recomputed over ranged ions, in the same format as `multiplicity_statistics`.

    Unlike `multiplicity_statistics_ranged_only`, this *recomputes* each
    event's multiplicity from how many of its ions are ranged, so events
    get reclassified into lower multiplicity classes rather than just
    having some ions excluded from a fixed classification. It is meant as
    an approximation of the evaporation multiplicity with dissociation
    products removed — see the biases below before relying on it as such.

    `species_index` is per-ion, as returned by
    `lime_apt.io.rrng.assign_species` (-1 unranged, -2 ambiguous, else a
    valid species index). Only ions with `species_index >= 0` are counted;
    the multiplicity of an event here is the number of *its* ions that are
    ranged, not the true number of ions it produced (`mult`, which this
    function ignores except to validate array lengths). An event with no
    ranged ions contributes nothing and does not appear in the result — there
    is no ranged ion to attribute it to.

    This is only an **approximation** of the true evaporation-event
    multiplicity, and a biased one:

    - A dissociation product's apparent mass-to-charge (from its share of
      the parent's momentum and charge) falls somewhere between the parent
      and fragment masses, generally landing in neither range. Dissociation
      products are therefore disproportionately unranged and get dropped,
      which pushes the ranged multiplicity of an event below its true
      multiplicity whenever dissociation occurred.
    - The same filter also drops genuine background ions that just don't
      belong to any defined range, indistinguishably from dropped
      dissociation products — there is no way to tell, from `species_index`
      alone, which of the two happened.
    - Dissociation that goes far enough (fragments split into pieces too
      small or too numerous to range at all) removes an event from this
      accounting entirely rather than merely lowering its multiplicity, so
      it is not captured as "reduced multiplicity" either.

    Because of this, the numbers this function returns are **not
    comparable to published PME values**, which are computed from the true
    (or as-measured) ion multiplicity, not a ranged subset of it. Use this
    function to characterize how much of the multiplicity signal survives
    ranging in *this* dataset, not as a substitute for
    `multiplicity_statistics`.
    """
    mult = np.asarray(mult)
    event = np.asarray(event)
    species_index = np.asarray(species_index)
    if not (mult.size == event.size == species_index.size):
        raise ValueError("mult, event and species_index must have the same length")

    ranged = species_index >= 0
    ranged_event = event[ranged]

    _, inverse, ranged_counts_per_event = np.unique(
        ranged_event, return_inverse=True, return_counts=True
    )
    ranged_mult = ranged_counts_per_event[inverse]

    return multiplicity_statistics(ranged_mult, ranged_event)


@dataclass
class EfficiencyCorrectedMultiplicity:
    """True (evaporation) event multiplicity distribution, recovered from an observed one.

    `multiplicities` runs `1..n_max`; `event_counts[i]` is the estimated
    number of events whose *true* multiplicity is `multiplicities[i]`, i.e.
    the number of ions that evaporated from that event before detection
    losses, not the number actually detected. `efficiency`/`efficiency_err`
    record the detection efficiency (and its uncertainty) the correction
    used — required by CONTRIBUTING.md ("Code conventions"): any output
    computed from an efficiency value must record which value it used,
    since efficiency is a per-dataset property, not a global setting.

    `pme` is the corresponding corrected PME (fraction of ions that would
    have belonged to a multiple event, had every ion been detected).
    `pme_err` is its total uncertainty, the quadratic sum of two
    independent parts (see `correct_multiplicity_for_efficiency`):
    `pme_err_efficiency`, from `efficiency_err`, and `pme_err_statistical`,
    from the statistics of the observed events.

    `event_counts_err` is the statistical standard error of each
    `event_counts` entry: the Poisson noise of the observed counts `N`,
    propagated through the inversion (the square root of the diagonal of
    `R^-1 diag(N) R^-T`). It shows the noise only. A step or a limit at the
    upper end of the observed distribution biases the corrected counts of
    the multiplicities below it by far more than this error, with
    alternating sign.

    `event_counts` entries can come out negative. With small, noisy
    observed counts that is the inversion reporting that the data cannot
    distinguish a small true count from zero (the entry is then within a
    few `event_counts_err` of zero). A negative entry many errors below
    zero means the observed distribution does not fit the model: it has a
    step or a limit at its upper end.

    See `correct_multiplicity_for_efficiency` for the independent-loss
    assumption this correction makes, and why it is violated by detector
    dead time.
    """

    efficiency: float
    efficiency_err: float
    multiplicities: np.ndarray
    event_counts: np.ndarray
    event_counts_err: np.ndarray
    pme: float
    pme_err: float
    pme_err_efficiency: float
    pme_err_statistical: float


def _response_matrix(n_max: int, efficiency: float) -> np.ndarray:
    """Binomial thinning matrix `R[k, n] = binom(n, k) * eps**k * (1 - eps)**(n - k)`.

    Rows are observed multiplicity `k = 1..n_max`, columns true multiplicity
    `n = 1..n_max` (both 1-indexed, stored 0-indexed). `R` is upper
    triangular: `binom(n, k) == 0` for `n < k` (an event can't yield more
    detected ions than it truly produced), so that half of the matrix is
    zeroed explicitly rather than left to `(1 - eps) ** (n - k)`, which
    would otherwise raise a negative base to a negative power there.
    """
    # imported here only: the kernel of the 3D PME volume needs no SciPy (#147)
    from scipy.special import comb

    n_values = np.arange(1, n_max + 1)
    k_grid, n_grid = np.meshgrid(n_values, n_values, indexing="ij")
    valid = n_grid >= k_grid

    matrix = np.zeros((n_max, n_max))
    matrix[valid] = (
        comb(n_grid[valid], k_grid[valid])
        * efficiency ** k_grid[valid]
        * (1.0 - efficiency) ** (n_grid[valid] - k_grid[valid])
    )
    return matrix


def _solve_true_event_counts(
    observed_event_counts: np.ndarray, efficiency: float, n_max: int
) -> np.ndarray:
    matrix = _response_matrix(n_max, efficiency)
    return np.linalg.solve(matrix, observed_event_counts)


def _true_event_counts_statistical_error(observed_event_counts: np.ndarray, efficiency: float) -> np.ndarray:
    """Standard error of every corrected count from the Poisson noise of the observed counts.

    The corrected counts are `T = R^-1 N`, linear in the observed counts `N`, whose variances are
    `N` and which are independent of each other. The covariance of `T` is therefore
    `R^-1 diag(N) R^-T`; its diagonal is `sum_k (R^-1)[n, k]**2 * N[k]`.
    """
    n_max = observed_event_counts.size
    inverse = np.linalg.solve(_response_matrix(n_max, efficiency), np.eye(n_max))
    return np.sqrt(inverse**2 @ observed_event_counts)


def _pme_from_true_event_counts(event_counts: np.ndarray) -> float:
    multiplicities = np.arange(1, event_counts.size + 1)
    ion_counts = multiplicities * event_counts
    total_ions = ion_counts.sum()
    if total_ions <= 0:
        return float("nan")
    multi_ions = ion_counts[multiplicities > 1].sum()
    return float(multi_ions / total_ions)


def _corrected_pme_statistical_error(
    observed_event_counts: np.ndarray, true_event_counts: np.ndarray, efficiency: float
) -> float:
    """Statistical standard error of the corrected PME from the observed events.

    The corrected PME is a function of the observed event counts `N_k`,
    `PME(T)` with `T = R^-1 N`. Its gradient is `w = R^-T grad_T PME`, with
    `d PME / d T_n = n ([n > 1] - PME) / sum_n n T_n`. With independent
    events, each observed event contributes `w_k` of its multiplicity `k`
    (the linearized residual; `sum_k N_k w_k = 0` since PME does not change
    with a common scale of all counts), and the variance is that of a sum
    over events, `n_E / (n_E - 1) * sum_k N_k w_k^2` — the same estimator as
    `MultiplicityStatistics.pme_err`, which it reduces to for `R = I`.
    NaN for fewer than two events.
    """
    n_events = float(observed_event_counts.sum())
    n_values = np.arange(1, true_event_counts.size + 1)
    total_ions = float(np.sum(n_values * true_event_counts))
    if n_events < 2 or total_ions <= 0:
        return float("nan")
    pme = _pme_from_true_event_counts(true_event_counts)
    gradient_true = n_values * ((n_values > 1) - pme) / total_ions
    gradient_observed = np.linalg.solve(_response_matrix(n_values.size, efficiency).T, gradient_true)
    variance = n_events / (n_events - 1) * float(np.sum(observed_event_counts * gradient_observed**2))
    return float(np.sqrt(variance))


def correct_multiplicity_for_efficiency(
    stats: MultiplicityStatistics,
    efficiency: float,
    efficiency_err: float = 0.0,
    n_max: int | None = None,
) -> EfficiencyCorrectedMultiplicity:
    """Correct an observed event multiplicity distribution for finite detection efficiency.

    Detection efficiency thins the true (evaporation) multiplicity `n` of
    each event down to an observed multiplicity `k` by dropping each of
    its ions independently with probability `1 - efficiency`, i.e.
    `k ~ Binomial(n, efficiency)`. `_response_matrix` builds that mapping
    as the square matrix `R[k, n]` over `n = 1..n_max`; this function
    solves `R @ true_event_counts = observed_event_counts` for
    `true_event_counts`, i.e. inverts the thinning rather than modeling
    it forward. `R` is upper triangular (see `_response_matrix`); a direct
    solve, no regularization.

    **What the inversion is good for.** For the corrected PME the problem
    is well conditioned at the efficiencies of the instruments this
    code is used with (0.55-0.80): the PME depends on the number of true
    single events and on the total number of ions, and the upper end of
    the distribution hardly enters either. For the single corrected counts
    it is not: the condition number of `R` with `n_max = 15` is 270 at an
    efficiency of 0.80 and 1.1e6 at 0.55, and the rows of `R^-1` alternate
    in sign with coefficients that grow towards the upper end. A step or a
    limit near the upper end of the observed distribution therefore
    distorts the corrected counts of the three or four multiplicities
    below it (on some LEAP 5000 XS datasets a surplus of events at m = 8;
    the corrected counts are reliable up to about m = 4 there), while the
    corrected PME moves by well under one percentage point.
    `event_counts_err` is the statistical error of each corrected count
    (`_true_event_counts_statistical_error`); it does not contain that
    distortion.

    `stats` is the *observed* distribution, e.g. from
    `multiplicity_statistics`; only `stats.multiplicities` and
    `stats.event_counts` are used — the correction operates on events, not
    ions, because the thinning model above is per event. `n_max` is the
    largest true multiplicity considered; it defaults to the largest
    *observed* one, which means any true events of multiplicity above
    `n_max` are implicitly assumed not to occur. If that assumption is
    wrong, the correction underestimates the true high-multiplicity
    population on top of the dead-time bias below — pass an explicit,
    larger `n_max` if there is reason to expect true multiplicities beyond
    the observed range.

    `pme_err` has two independent parts, added in quadrature:

    - `pme_err_efficiency`: `efficiency_err`, if given, propagated by
      recomputing the correction at `efficiency - efficiency_err` and
      `efficiency + efficiency_err` (clamped to `(0, 1]`) and taking half
      the resulting spread in `pme`; 0 without it.
    - `pme_err_statistical`: the statistics of the observed events,
      propagated analytically through the matrix solve
      (`_corrected_pme_statistical_error`), over events as in
      `MultiplicityStatistics.pme_err`.

    Neither contains the dead-time bias below, which is systematic.

    **This model assumes independent per-ion detection loss, which detector
    dead time violates.** Ions from the same event tend to arrive close
    together in time (and, for a delay-line detector, that matters jointly
    with their spatial separation — see `lime_apt.analysis.detector` and
    docs/user_guide.md#dead-time-evidence, "Dead-time analysis: direct evidence"),
    and the detector preferentially loses one of two closely-spaced hits.
    That loss is therefore correlated across the ions of one event, not
    independent as the binomial model assumes, and the correlation is
    strongest exactly where multiplicity is highest. This correction
    therefore systematically **underestimates** the true loss at high
    multiplicities: it corrects for the fraction of loss that is
    independent, but not for the additional, correlated fraction dead time
    adds on top. Treat corrected high-multiplicity counts and the
    corrected PME as lower bounds on the true effect of finite efficiency,
    not as exact figures.
    """
    if not 0.0 < efficiency <= 1.0:
        raise ValueError(f"efficiency must be in (0, 1], got {efficiency!r}")
    if efficiency_err < 0.0:
        raise ValueError(f"efficiency_err must be >= 0, got {efficiency_err!r}")

    observed_multiplicities = np.asarray(stats.multiplicities)
    observed_event_counts = np.asarray(stats.event_counts, dtype=float)
    if observed_multiplicities.size == 0:
        raise ValueError("stats has no multiplicities to correct")
    if np.any(observed_multiplicities < 1):
        raise ValueError("multiplicity correction assumes multiplicities >= 1")

    largest_observed = int(observed_multiplicities.max())
    if n_max is None:
        n_max = largest_observed
    elif n_max < largest_observed:
        raise ValueError(
            f"n_max ({n_max}) must be >= the largest observed multiplicity "
            f"({largest_observed})"
        )

    observed = np.zeros(n_max, dtype=float)
    observed[observed_multiplicities - 1] = observed_event_counts

    true_event_counts = _solve_true_event_counts(observed, efficiency, n_max)
    pme = _pme_from_true_event_counts(true_event_counts)

    if efficiency_err > 0.0:
        eps_lo = max(efficiency - efficiency_err, np.nextafter(0.0, 1.0))
        eps_hi = min(efficiency + efficiency_err, 1.0)
        pme_lo = _pme_from_true_event_counts(
            _solve_true_event_counts(observed, eps_lo, n_max)
        )
        pme_hi = _pme_from_true_event_counts(
            _solve_true_event_counts(observed, eps_hi, n_max)
        )
        pme_err_efficiency = abs(pme_hi - pme_lo) / 2.0
    else:
        pme_err_efficiency = 0.0
    pme_err_statistical = _corrected_pme_statistical_error(observed, true_event_counts, efficiency)

    return EfficiencyCorrectedMultiplicity(
        efficiency=efficiency,
        efficiency_err=efficiency_err,
        multiplicities=np.arange(1, n_max + 1),
        event_counts=true_event_counts,
        event_counts_err=_true_event_counts_statistical_error(observed, efficiency),
        pme=pme,
        pme_err=float(np.hypot(pme_err_efficiency, pme_err_statistical)),
        pme_err_efficiency=pme_err_efficiency,
        pme_err_statistical=pme_err_statistical,
    )


@dataclass
class MultiplicityVolume:
    """Local PME on a regular 3D grid over the reconstruction volume.

    `x_edges`/`y_edges`/`z_edges` are the bin edges (nm) along each axis,
    cubes of `bin_size` covering the data's own bounding box. `count_volume`
    is the total ion count per voxel (of the selected ions, for a selection
    of `multiplicity_volume`); `pme_volume` is the local PME (the
    fraction of those ions with `mult > 1`), `NaN` where
    `count_volume < min_counts`. `pme_err_volume` is its statistical error
    over events (`lime_apt.analysis.event_ratio.ratio_over_events`, each
    event contributing only its ions in that voxel; docs/user_guide.md#statistics-local), NaN where `pme_volume` is and for a voxel with fewer than
    two contributing events; `None` if `multiplicity_volume` was not given
    the per-ion `event`.

    The voxelization of EPOSA's `dataEvaluation '3d Multiplicity'` (legacy
    MATLAB application) instead discards any voxel below 1% of the mean
    voxel occupancy — a threshold that is itself undocumented in the legacy
    source and, being relative to the
    mean, changes meaning with the data. `min_counts` (default 1, i.e. only
    genuinely empty voxels are excluded) replaces it with an explicit
    absolute count.
    """

    x_edges: np.ndarray
    y_edges: np.ndarray
    z_edges: np.ndarray
    pme_volume: np.ndarray
    count_volume: np.ndarray
    pme_err_volume: np.ndarray | None = None


def _cube_edges(values: np.ndarray, bin_size: float) -> np.ndarray:
    return _cube_edges_between(values.min(), values.max(), bin_size)


@dataclass
class MultiplicityCounts:
    """The two ion counts per voxel a `MultiplicityVolume` is built from (`multiplicity_counts`):
    `count_volume`, all (selected) ions, and `multi_volume`, those of them in multiple events
    (`mult > 1`), on the grid `x_edges`/`y_edges`/`z_edges`. They depend on the coordinates,
    `mult`, the voxel size, the ROI and the ion selection only -- not on `min_counts` -- so a view
    can keep them and build the volume for another minimum occupancy without counting again
    (`multiplicity_volume_from_counts`)."""

    x_edges: np.ndarray
    y_edges: np.ndarray
    z_edges: np.ndarray
    count_volume: np.ndarray
    multi_volume: np.ndarray


def _in_roi(x, y, z, roi):
    (x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi) = roi
    return (
        (x >= x_lo) & (x <= x_hi)
        & (y >= y_lo) & (y <= y_hi)
        & (z >= z_lo) & (z <= z_hi)
    )  # fmt: skip


def multiplicity_counts(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    mult: np.ndarray,
    bin_size: float,
    roi: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
    *,
    species_index: np.ndarray | None = None,
    species: Sequence[int] | None = None,
    block_size: int | None = None,
    n_threads: int | None = None,
    cancel=None,
) -> MultiplicityCounts:
    """The voxel counts of `multiplicity_volume` (same grid, same `roi`, `species_index` and
    `species` conventions).

    Counted in blocks of `block_size` ions (None: `VOLUME_BLOCK`) on a thread pool (`lime_apt.core.histogram.
    count_volumes`; `n_threads` None chooses from the free memory, `cancel` is checked before
    every block): bit-identical to one `np.histogramdd` over all ions, as the counts are whole
    numbers.
    """
    mult = np.asarray(mult)
    if species is None:
        per_ion = (mult,)

        def make_selections(mult):
            def selections(start, stop):
                return None, mult[start:stop] > 1

            return selections
    else:
        if species_index is None:
            raise ValueError("species needs species_index, the species of every ion")
        species = np.asarray(list(species), dtype=np.int64)
        per_ion = (mult, np.asarray(species_index))

        def make_selections(mult, species_index):
            # The grid is that of all ions; only what is counted on it is the selection.
            def selections(start, stop):
                selected = np.isin(species_index[start:stop], species)
                return selected, selected & (mult[start:stop] > 1)

            return selections

    return _counts_on_grid(x, y, z, per_ion, make_selections, bin_size, roi, block_size, n_threads, cancel)


def _counts_on_grid(x, y, z, per_ion, make_selections, bin_size, roi, block_size, n_threads, cancel):
    """The two voxel counts of `multiplicity_counts` and `molecular_ion_counts`: the grid of the
    ions (in the `roi`) and, on it, the counts of the two masks `make_selections(*per_ion)(start,
    stop)` gives per block (`per_ion`: the per-ion arrays it needs, cut to the `roi` with the
    coordinates)."""
    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)
    if roi is not None:
        in_roi = _in_roi(x, y, z, roi)
        x, y, z = x[in_roi], y[in_roi], z[in_roi]
        per_ion = tuple(a[in_roi] for a in per_ion)

    found = extremes_in_blocks((x, y, z), block_size=block_size, n_threads=n_threads, cancel=cancel)
    if found is None:
        x[:0].min()  # no ion: the ValueError `min()` of an empty array raises
    (x_lo, y_lo, z_lo), (x_hi, y_hi, z_hi) = found
    x_edges = _cube_edges_between(x_lo, x_hi, bin_size)
    y_edges = _cube_edges_between(y_lo, y_hi, bin_size)
    z_edges = _cube_edges_between(z_lo, z_hi, bin_size)

    # In blocks of ions (issue #51): at once, the stacked samples, the copies of the multiple-event
    # ions and the index arrays of `np.histogramdd` took 3.1 GiB for 65 million ions.
    count_volume, multi_volume = count_volumes(
        x, y, z, [x_edges, y_edges, z_edges], make_selections(*per_ion),
        block_size=block_size, n_threads=n_threads, cancel=cancel,
    )  # fmt: skip
    return MultiplicityCounts(x_edges, y_edges, z_edges, count_volume, multi_volume)


def molecular_ion_counts(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    species_index: np.ndarray,
    n_atoms: np.ndarray,
    bin_size: float,
    roi: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
    *,
    block_size: int | None = None,
    n_threads: int | None = None,
    cancel=None,
) -> MultiplicityCounts:
    """The voxel counts of the 3D volume of PMI, the probability of molecular ions (issue #122),
    on the grid of `multiplicity_counts` (that of all ions in the `roi`, the same voxels as the
    PME's). `count_volume` holds the *ranged* ions of a voxel (`species_index >= 0`), `multi_volume`
    those of them of a molecular species (`n_atoms[species] > 1`) -- the two sets of
    `lime_apt.analysis.composition.molecular_ion_fraction` (`ranged_and_molecular`), so summed over
    all voxels they are that function's `n_assigned` and `n_molecular` of the whole tip, and the
    voxel's PMI `multi_volume / count_volume` is the Composition tab's PMI of the ions in it.
    Unranged (-1) and ambiguous (-2) ions are in neither count.

    `species_index` is per ion, as from `lime_apt.io.rrng.assign_species` with `on_overlap="mark"`,
    `n_atoms` per species (`RrngData.n_atoms`). Counted over ions, as the PMI of the whole tip is;
    the error over events of the whole tip is not carried per voxel (the PME volume has none either,
    `multiplicity_volume_from_counts`). Use `multiplicity_volume_from_counts` on the result to get
    the volume: its `pme_volume` then holds the PMI, NaN where fewer than `min_counts` ranged ions
    lie in the voxel. Detection efficiency: a PMI is a share of ranged ions and is not corrected for
    it; ions lost to the detector's efficiency or dead time are missing from both counts.
    """
    species_index = np.asarray(species_index)
    n_atoms = np.asarray(n_atoms)

    def make_selections(species_index):
        return _molecular_selections(species_index, n_atoms)

    return _counts_on_grid(x, y, z, (species_index,), make_selections, bin_size, roi, block_size, n_threads, cancel)


def _molecular_selections(species_index: np.ndarray, n_atoms: np.ndarray):
    """`selections(start, stop)` of the ranged ions and of the molecular ones among them (a mask
    over all ions of the block, as `count_histograms` wants it)."""

    def selections(start, stop):
        ranged, molecular_of_ranged = ranged_and_molecular(species_index[start:stop], n_atoms)
        molecular = np.zeros(ranged.shape, dtype=bool)
        molecular[ranged] = molecular_of_ranged
        return ranged, molecular

    return selections


def multiplicity_volume_from_counts(counts: MultiplicityCounts, min_counts: int = 1) -> MultiplicityVolume:
    """`multiplicity_volume` (without `pme_err_volume`) from its voxel counts."""
    with np.errstate(divide="ignore", invalid="ignore"):
        pme_volume = np.where(
            counts.count_volume >= min_counts, counts.multi_volume / counts.count_volume, np.nan
        )
    return MultiplicityVolume(
        x_edges=counts.x_edges,
        y_edges=counts.y_edges,
        z_edges=counts.z_edges,
        pme_volume=pme_volume,
        count_volume=counts.count_volume,
    )


def multiplicity_volume(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    mult: np.ndarray,
    bin_size: float,
    roi: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
    min_counts: int = 1,
    event: np.ndarray | None = None,
    *,
    species_index: np.ndarray | None = None,
    species: Sequence[int] | None = None,
) -> MultiplicityVolume:
    """Local PME on a regular 3D grid of `bin_size`-nm cubes over the reconstruction volume.

    `x`/`y`/`z` are the per-ion reconstruction coordinates (nm); `mult` is
    the per-ion multiplicity. Two `numpy.histogramdd` calls on the same
    edges — one over all ions, one over ions with `mult > 1` — replace a
    per-ion loop; the local PME is their elementwise ratio.

    `roi`, if given, is a cuboid `((x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi))`
    in reconstruction coordinates; ions outside it are dropped before
    anything else (including before the grid edges are chosen, so the grid
    covers just the ROI, not the whole specimen) — same convention as
    `lime_apt.analysis.interface.concentration_volume`'s `roi`.

    See `MultiplicityVolume` for `min_counts`, which replaces the legacy
    voxelization's undocumented, mean-relative discard threshold with an
    explicit absolute one. `event`, the per-ion event index, is only needed
    for `pme_err_volume`; without it that stays `None`.

    `species`, if given, restricts the PME to a selection of ions (issue #82): those whose
    `species_index` (per ion, as from `lime_apt.io.rrng.assign_species` with
    `on_overlap="mark"`: -1 unranged, -2 ambiguous) is one of `species`. A voxel's PME is then
    the fraction of its *selected* ions that lie in a multiple event, each keeping the
    multiplicity of its whole event, selected or not (docs/user_guide.md#volume-3d-local-pme, "Local PME
    of a selection");
    `count_volume` and `min_counts` refer to the selected ions. `species=(-1,)` selects the
    unranged ions, an ambiguous ion is selected only by -2 explicitly. The grid stays that of all
    ions (in the ROI), so the voxels of every selection coincide; a selection without ions gives
    a volume of NaN on it. None: every ion, bit-identical to a call without `species_index`.
    The error is taken over the events with selected ions in the voxel, over those ions only.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)
    mult = np.asarray(mult)
    if species is not None:
        if species_index is None:
            raise ValueError("species needs species_index, the species of every ion")
        species_index = np.asarray(species_index)

    if roi is not None:
        in_roi = _in_roi(x, y, z, roi)
        x, y, z, mult = x[in_roi], y[in_roi], z[in_roi], mult[in_roi]
        if event is not None:
            event = np.asarray(event)[in_roi]
        if species is not None:
            species_index = species_index[in_roi]

    if species is None:
        counts = multiplicity_counts(x, y, z, mult, bin_size)
    else:
        counts = multiplicity_counts(x, y, z, mult, bin_size, species_index=species_index, species=species)
    volume = multiplicity_volume_from_counts(counts, min_counts)
    x_edges, y_edges, z_edges = counts.x_edges, counts.y_edges, counts.z_edges
    edges = [x_edges, y_edges, z_edges]
    count_volume, pme_volume = volume.count_volume, volume.pme_volume

    pme_err_volume = None
    if event is not None:
        shape = count_volume.shape
        axis_index = [histogram_bin_index(v, e) for v, e in zip((x, y, z), edges)]
        inside = (axis_index[0] >= 0) & (axis_index[1] >= 0) & (axis_index[2] >= 0)
        voxel = np.full(x.size, -1, dtype=np.int64)
        voxel[inside] = np.ravel_multi_index([a[inside] for a in axis_index], shape)
        if species is not None:
            voxel[~np.isin(species_index, np.asarray(list(species), dtype=np.int64))] = -1  # in no voxel
        errors =ratio_over_events(event, mult > 1, bin_index=voxel, n_bins=int(np.prod(shape)))
        pme_err_volume = np.where(np.isnan(pme_volume), np.nan, errors.ratio_err.reshape(shape))

    return MultiplicityVolume(
        x_edges=x_edges,
        y_edges=y_edges,
        z_edges=z_edges,
        pme_volume=pme_volume,
        count_volume=count_volume,
        pme_err_volume=pme_err_volume,
    )


@dataclass
class MultiplicityProfile:
    """1D profile of local PME along one axis of a `MultiplicityVolume`.

    `profile[k]` is the mean of `volume.pme_volume` over the two axes
    other than the chosen one, restricted to voxel index `k` along it;
    `edges` is that axis's own bin edges from `volume`, one longer than
    `profile` as usual.
    """

    edges: np.ndarray
    profile: np.ndarray


def multiplicity_profile(volume: MultiplicityVolume, axis: int) -> MultiplicityProfile:
    """Mean local PME along one axis of a `MultiplicityVolume`, averaged over the other two.

    Corresponds to EPOSA's `plot 'MultiProfile'` (legacy MATLAB
    application) in its raw (unsmoothed)
    form; this function does not reproduce the legacy plot's additional
    smoothing pass.

    `axis` is 0, 1 or 2 for x, y, z respectively (`volume`'s own axis
    order). Averaging skips `NaN` voxels (`np.nanmean`) rather than
    treating them as zero, so a voxel excluded from `volume.pme_volume` by
    `min_counts` there does not pull the profile down. A layer entirely
    made of `NaN` voxels along the profile axis is itself `NaN`.
    """
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2, got {axis!r}")

    other_axes = tuple(a for a in (0, 1, 2) if a != axis)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        profile = np.nanmean(volume.pme_volume, axis=other_axes)

    edges = (volume.x_edges, volume.y_edges, volume.z_edges)[axis]
    return MultiplicityProfile(edges=edges, profile=profile)


@dataclass
class VoxelHistogram:
    """Histogram of the values of the valid voxels of a volume (`voxel_value_histogram`).

    `edges` are the bin edges (one more than `counts`), starting at 0 and ending at or above 1;
    `counts[k]` the number of valid voxels with `edges[k] <= value < edges[k + 1]` (the last bin
    includes its upper edge); `n_valid` their number (`counts.sum()`), `mean` and `median` their
    values' (NaN without a valid voxel)."""

    edges: np.ndarray
    counts: np.ndarray
    n_valid: int
    mean: float
    median: float


def voxel_histogram_edges(bin_width: float) -> np.ndarray:
    """The bin edges of `voxel_value_histogram`: multiples of `bin_width` from 0 up to the first one
    at or above 1. Where `1 / bin_width` is a whole number N (0.01: 100), the edges are the
    fractions k / N, the same floats as a value k / N computed by a division: a local PME of 7 / 100
    lies in the bin [0.07, 0.08) and not, by a rounding error of the edge, in the one before."""
    if not (bin_width > 0 and np.isfinite(bin_width)):
        raise ValueError(f"bin_width must be a positive number, got {bin_width!r}")
    per_unit = 1.0 / bin_width
    if abs(per_unit - round(per_unit)) < 1e-9:
        n = round(per_unit)
        return np.arange(n + 1) / n
    n = int(np.ceil(per_unit - 1e-9))
    edges = np.arange(n + 1) * bin_width
    edges[-1] = max(edges[-1], 1.0)
    return edges


def voxel_value_histogram(
    values: np.ndarray,
    bin_width: float,
    valid: np.ndarray | None = None,
    *,
    statistics: tuple[int, float, float] | None = None,
) -> VoxelHistogram:
    """Histogram of the local PME (or any fraction between 0 and 1) of the valid voxels of a volume,
    e.g. `MultiplicityVolume.pme_volume`: how the voxel values are distributed.

    `valid` marks the voxels that count (default: the finite ones, `NaN` is a voxel below the
    minimum occupancy and has no value); voxels are counted unweighted, whatever their occupancy.
    The values are used as given -- the same array a view shows --, no computation over the ions.
    Bins of `bin_width` from 0 to at or above 1 (`voxel_histogram_edges`); the sum of the counts is
    the number of valid voxels. `statistics`, `(n_valid, mean, median)` of the same values from an
    earlier call (they do not depend on `bin_width`), is taken as it is: a view that changes the bin
    width does not compute the median of millions of voxels again."""
    edges = voxel_histogram_edges(bin_width)
    values = np.asarray(values)
    if valid is None:
        valid = np.isfinite(values)
    chosen = values[valid]
    if chosen.size and (chosen.min() < 0.0 or chosen.max() > edges[-1]):
        raise ValueError("the values of the valid voxels must lie between 0 and 1")
    counts, _ = np.histogram(chosen, bins=edges)
    if statistics is not None:
        return VoxelHistogram(edges, counts, *statistics)
    if chosen.size == 0:
        return VoxelHistogram(edges, counts, 0, float("nan"), float("nan"))
    return VoxelHistogram(edges, counts, int(chosen.size), float(chosen.mean()), float(np.median(chosen)))


def projection_edges(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    bin_size: float,
    projection: Projection,
    *,
    block_size: int | None = None,
    n_threads: int | None = None,
    cancel=None,
) -> tuple[np.ndarray, np.ndarray]:
    """The pixel edges of a 2D map of `projection` (issues #72, #76): squares of `bin_size` nm
    from the smallest coordinate of every ion along each axis of the map, by the rule of the 3D
    grid (`multiplicity_counts`: min + k * bin_size, up to past the largest). For the top view
    and the side view at 0 or 90 deg these are exactly the edges of the 3D grid along the map's
    axes; for another angle the horizontal edges come from the extremes of u at that angle. Every
    map of the same size and projection has these edges, so the PME and the field maps coincide,
    and maps whose sizes are integer multiples of each other share every edge up to the end of
    the coarser grid (whose last edge may lie up to one coarse pixel beyond the finer one's)."""
    columns = projection.columns(x, y, z)
    n = int(np.asarray(x).shape[0])
    found = extremes_of_blocks(columns, n, block_size=block_size, n_threads=n_threads, cancel=cancel)
    if found is None:
        np.asarray(x)[:0].min()  # no ion: the ValueError `min()` of an empty array raises
    (h_lo, v_lo), (h_hi, v_hi) = found
    return _cube_edges_between(h_lo, h_hi, bin_size), _cube_edges_between(v_lo, v_hi, bin_size)


@dataclass
class MultiplicityMapCounts:
    """The two ion counts per pixel of a 2D map of local PME (issues #72, #76), summed along the
    direction of view of `projection`: `count_map`, all (selected) ions, and `multi_map`, those
    of them in multiple events, on `h_edges` x `v_edges` (horizontal, vertical axis of the
    projection, `Projection.axis_names`). Like `MultiplicityCounts` they do not depend on the
    minimum occupancy."""

    projection: Projection
    h_edges: np.ndarray
    v_edges: np.ndarray
    count_map: np.ndarray
    multi_map: np.ndarray


@dataclass
class MultiplicityMap:
    """Pooled local PME on the pixels of a projection: `pme_map` = `multi_map` / `count_map`, both
    summed along the direction of view (not a mean of voxel PMEs), NaN where `count_map` is below
    `min_counts`. No error per pixel: the 3D view shows none either (docs/user_guide.md#volume-3d-pooled-pme)."""

    projection: Projection
    h_edges: np.ndarray
    v_edges: np.ndarray
    pme_map: np.ndarray
    count_map: np.ndarray
    multi_map: np.ndarray
    min_counts: int


def multiplicity_map_counts(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    mult: np.ndarray,
    bin_size: float,
    projection: Projection,
    *,
    species_index: np.ndarray | None = None,
    species: Sequence[int] | None = None,
    edges: tuple[np.ndarray, np.ndarray] | None = None,
    block_size: int | None = None,
    n_threads: int | None = None,
    cancel=None,
) -> MultiplicityMapCounts:
    """The pixel counts of a 2D map of local PME along `projection` (issues #72, #76): every ion,
    or the selection `species` of `species_index` as for `multiplicity_counts` (each selected
    ion with the multiplicity of its whole event; -1 unranged; the grid that of all ions), summed
    along the direction of view onto pixels of `bin_size` nm (`projection_edges`, or `edges` if
    given). Counted in blocks on a thread pool like the 3D counts (`count_histograms`).

    For the top view the counts are those of `multiplicity_counts` summed along z, for the side
    view at 0 deg summed along y, at 90 deg along x -- bit for bit, the grids being the same."""
    mult = np.asarray(mult)
    if species is not None:
        if species_index is None:
            raise ValueError("species needs species_index, the species of every ion")
        species_index = np.asarray(species_index)
        species = np.asarray(list(species), dtype=np.int64)

    if species is None:
        def selections(start, stop):
            return None, mult[start:stop] > 1
    else:
        def selections(start, stop):
            selected = np.isin(species_index[start:stop], species)
            return selected, selected & (mult[start:stop] > 1)

    return _counts_on_projection(x, y, z, selections, bin_size, projection, edges, block_size, n_threads, cancel)


def _counts_on_projection(x, y, z, selections, bin_size, projection, edges, block_size, n_threads, cancel):
    """The two pixel counts of `multiplicity_map_counts` and `molecular_ion_map_counts` for the
    masks `selections(start, stop)` gives, on `edges` (None: `projection_edges`)."""
    if edges is None:
        edges = projection_edges(x, y, z, bin_size, projection, block_size=block_size, n_threads=n_threads, cancel=cancel)
    h_edges, v_edges = edges
    n = int(np.asarray(x).shape[0])
    count_map, multi_map = count_histograms(
        projection.columns(x, y, z), n, [h_edges, v_edges], selections,
        block_size=block_size, n_threads=n_threads, cancel=cancel, purpose="map histograms",
    )  # fmt: skip
    return MultiplicityMapCounts(projection, h_edges, v_edges, count_map, multi_map)


def molecular_ion_map_counts(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    species_index: np.ndarray,
    n_atoms: np.ndarray,
    bin_size: float,
    projection: Projection,
    *,
    edges: tuple[np.ndarray, np.ndarray] | None = None,
    block_size: int | None = None,
    n_threads: int | None = None,
    cancel=None,
) -> MultiplicityMapCounts:
    """The pixel counts of a 2D map of PMI (issue #122) along `projection`: `count_map` the ranged
    ions, `multi_map` those of a molecular species, summed along the direction of view onto the
    pixels `multiplicity_map_counts` has (same edges). Defined as `molecular_ion_counts`; for the
    top view and the side views at 0 and 90 deg the counts are those summed along z, y or x, bit
    for bit. `multiplicity_map_from_counts` and `multiplicity_map_profile` turn them into the map
    and the pooled profile of PMI."""
    selections = _molecular_selections(np.asarray(species_index), np.asarray(n_atoms))
    return _counts_on_projection(x, y, z, selections, bin_size, projection, edges, block_size, n_threads, cancel)


@dataclass
class AtomMapCounts:
    """The atoms of the decomposed composition per pixel of a 2D map (issue #126): `atoms[k]` the
    atoms of element `element_names[k]` in the ranged ions of each pixel (int64, shape
    (n_elements, len(h_edges) - 1, len(v_edges) - 1)), summed along the direction of view of
    `projection`. The local atom fraction of an element is its row over the sum of all rows."""

    projection: Projection
    h_edges: np.ndarray
    v_edges: np.ndarray
    element_names: list[str]
    atoms: np.ndarray


def atom_map_counts(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    species_index: np.ndarray,
    species_composition,
    bin_size: float,
    projection: Projection,
    *,
    edges: tuple[np.ndarray, np.ndarray] | None = None,
    block_size: int | None = None,
    n_threads: int | None = None,
    cancel=None,
) -> AtomMapCounts:
    """The atoms of every element per pixel of `projection` (issue #126), by the rule of the
    Composition tab's `atomic_composition`: every ranged ion (`species_index >= 0`; unranged -1 and
    ambiguous -2 count nothing) contributes the atoms of its species (`composition.element_atoms`),
    a molecular ion every atom of its formula. Counted as ions per pixel and species (one histogram
    with the species as a third axis, `count_histograms` in blocks on threads), then multiplied by
    the atoms of each species, so the pixels add up to `atomic_composition`'s `atom_counts` exactly.
    The pixels are those of `multiplicity_map_counts` (`projection_edges`, or `edges`)."""
    species_index = np.asarray(species_index)
    names, atoms_of = element_atoms(species_composition)
    if edges is None:
        edges = projection_edges(x, y, z, bin_size, projection, block_size=block_size, n_threads=n_threads, cancel=cancel)
    h_edges, v_edges = edges
    n_species = atoms_of.shape[0]
    if n_species == 0:  # a range file without a species: no atom anywhere
        shape = (0, h_edges.size - 1, v_edges.size - 1)
        return AtomMapCounts(projection, h_edges, v_edges, names, np.zeros(shape, dtype=np.int64))
    species_edges = np.arange(n_species + 1, dtype=np.float64) - 0.5
    plane = projection.columns(x, y, z)

    def columns(start, stop):
        h, v = plane(start, stop)
        return h, v, species_index[start:stop]

    def selections(start, stop):
        return (species_index[start:stop] >= 0,)

    n = int(np.asarray(x).shape[0])
    (ions,) = count_histograms(
        columns, n, [h_edges, v_edges, species_edges], selections,
        block_size=block_size, n_threads=n_threads, cancel=cancel, purpose="atom map histograms",
    )  # fmt: skip
    ions = np.rint(ions).astype(np.int64)  # whole counts, exact in float64 below 2**53
    atoms = np.moveaxis(ions @ atoms_of, -1, 0)
    return AtomMapCounts(projection, h_edges, v_edges, names, np.ascontiguousarray(atoms))


def multiplicity_map_from_counts(counts: MultiplicityMapCounts, min_counts: int = 1) -> MultiplicityMap:
    """`MultiplicityMap` from its pixel counts: pooled PME where a pixel has `min_counts` ions."""
    with np.errstate(divide="ignore", invalid="ignore"):
        pme_map = np.where(counts.count_map >= min_counts, counts.multi_map / counts.count_map, np.nan)
    return MultiplicityMap(
        counts.projection, counts.h_edges, counts.v_edges, pme_map, counts.count_map, counts.multi_map, int(min_counts)
    )


def multiplicity_map_profile(counts: MultiplicityMapCounts, axis: int, min_counts: int = 1) -> MultiplicityProfile:
    """Pooled local PME along one axis of a 2D map (0 horizontal, 1 vertical): for every slice
    across that axis, its ions of multiple events over all its ions, both summed over the other
    axis -- the PME of the slice's ions, NaN where the slice has fewer than `min_counts` of them
    (the minimum occupancy applies to the slice's sum, not to its pixels).

    Not the same as `multiplicity_profile`, the 3D view's profile, which averages the voxel PMEs
    unweighted: there a sparsely filled voxel at the edge of the specimen counts as much as a
    full one in its middle. The two differ wherever the PME varies with the occupancy."""
    if axis not in (0, 1):
        raise ValueError(f"axis must be 0 (horizontal) or 1 (vertical), got {axis!r}")
    other = 1 - axis
    count = counts.count_map.sum(axis=other)
    multi = counts.multi_map.sum(axis=other)
    with np.errstate(divide="ignore", invalid="ignore"):
        profile = np.where(count >= min_counts, multi / count, np.nan)
    return MultiplicityProfile(edges=(counts.h_edges, counts.v_edges)[axis], profile=profile)


@dataclass
class MultiplicityProfileByField:
    """PME as a function of an arbitrary per-ion quantity, binned.

    Generalizes `multiplicity_profile` (a spatial axis, read off a
    pre-built `MultiplicityVolume`) to any per-ion quantity taken directly
    — reconstruction coordinate, detector coordinate, mass, voltage,
    whatever `field` happens to hold — without first building a 3D grid
    over it: `field` is binned directly, and each bin's PME is that bin's
    `mult > 1` ion count over its total ion count, the same computation
    `multiplicity_proxigram` does for signed distance to a plane.

    `edges` are `field`'s own bin edges, one longer than
    `fraction`/`n_ions`/`fraction_err` as usual. `n_ions[k]` is the ion
    count in bin `k`; `fraction[k]` is the fraction of those with
    `mult > 1` (PME, restricted to that bin); `fraction_err` is its
    statistical error over events: the ratio estimator of
    `lime_apt.analysis.event_ratio.ratio_over_events`, each event contributing
    only its ions in that bin (docs/user_guide.md#statistics-local). NaN for a
    bin with fewer than two contributing events.
    """

    edges: np.ndarray
    fraction: np.ndarray
    n_ions: np.ndarray
    fraction_err: np.ndarray


def multiplicity_profile_by_field(
    field: np.ndarray,
    mult: np.ndarray,
    n_bins: int | None = None,
    bin_width: float | None = None,
    *,
    event: np.ndarray,
) -> MultiplicityProfileByField:
    """PME over `field`, binned, for any per-ion quantity.

    `field` and `mult` are per-ion arrays of equal length. Bins cover
    `field`'s own `(min, max)` range; give exactly one of `n_bins` (an
    explicit bin count, like `numpy.histogram`) or `bin_width` (a fixed bin
    width, like `multiplicity_proxigram`'s default binning) — passing both
    or neither raises `ValueError`, since which one takes precedence would
    otherwise have to be decided arbitrarily.

    `event` is the per-ion event index, for `fraction_err` (see
    `MultiplicityProfileByField`).
    """
    field = np.asarray(field)
    mult = np.asarray(mult)
    event = np.asarray(event)
    if not (field.size == mult.size == event.size):
        raise ValueError("field, mult and event must have the same length")
    if (n_bins is None) == (bin_width is None):
        raise ValueError("give exactly one of n_bins or bin_width")

    lo = float(field.min())
    hi = float(field.max())

    if n_bins is not None:
        if n_bins < 1:
            raise ValueError("n_bins must be >= 1")
        if hi <= lo:
            hi = lo + 1.0
        edges = np.linspace(lo, hi, n_bins + 1)
    else:
        if bin_width <= 0:
            raise ValueError("bin_width must be positive")
        span = max(hi - lo, 0.0)
        computed_bins = max(int(np.ceil(span / bin_width)), 1)
        edges = lo + np.arange(computed_bins + 1) * bin_width

    n_ions, edges = np.histogram(field, bins=edges)
    n_multi, _ = np.histogram(field[mult > 1], bins=edges)

    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = n_multi / n_ions
    fraction_err = ratio_over_events(
        event, mult > 1, bin_index=histogram_bin_index(field, edges), n_bins=edges.size - 1
    ).ratio_err

    return MultiplicityProfileByField(
        edges=edges, fraction=fraction, n_ions=n_ions, fraction_err=fraction_err
    )


@dataclass
class MultiplicityProxigram:
    """PME as a function of signed distance to an interface plane.

    `edges` are the distance bin edges (nm, same sign convention as
    `lime_apt.analysis.interface.signed_distance_to_plane` — negative on
    one side of the plane, positive on the other, according to the
    plane's `normal`). `n_ions[k]` is the ion count in bin `k`;
    `fraction[k]` is the fraction of those with `mult > 1` (PME, restricted
    to that bin); `fraction_err` is its
    statistical error over events: the ratio estimator of
    `lime_apt.analysis.event_ratio.ratio_over_events`, each event contributing
    only its ions in that bin (docs/user_guide.md#statistics-local). NaN for a
    bin with fewer than two contributing events.
    """

    edges: np.ndarray
    fraction: np.ndarray
    n_ions: np.ndarray
    fraction_err: np.ndarray


def multiplicity_proxigram(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    mult: np.ndarray,
    plane: Plane | None,
    bins: int | np.ndarray | None = None,
    *,
    event: np.ndarray,
    cancel=None,
    ion_mask=None,
    position=None,
) -> MultiplicityProxigram:
    """PME over signed distance to `plane`, binned.

    Corresponds to EPOSA's `dataEvaluation 'MultiplicityProxigram'` /
    `plot 'ProxigramMulti'` (legacy MATLAB application): the fraction of ions
    from multiple events, plotted against distance to the interface.

    `x`/`y`/`z`/`mult` are the per-ion arrays; `plane` (e.g. from
    `lime_apt.analysis.interface.fit_plane`) supplies the interface and
    its orientation via `signed_distance_to_plane`. `bins` is passed
    through to `numpy.histogram` (an int bin count or explicit edges) if
    given; by default (`bins=None`), edges of width 0.5 nm — the legacy
    application's own default bin width — are built to cover the actual
    distance range of the data.

    `event` is the per-ion event index, for `fraction_err` (see
    `MultiplicityProxigram`).

    `ion_mask`, if given, is a function `(x, y, z) -> bool array` called per block: the ions for
    which it is False are left out altogether, as if they were not in the arrays (the ions in the
    voxels near the specimen's surface, `lime_apt.analysis.isosurface.valid_ion_mask`, issue #111).
    Without it the ions are gone through exactly as before.

    `position`, if given, is a function `(x, y, z) -> float array` called per block that replaces the
    signed distance to `plane` (which may then be None): the cylinder profile of
    `lime_apt.analysis.cylinder` bins by the position along its axis this way, with everything else
    -- counts, bins, the error over events -- taken from here (issue #127). Without it the distance to
    `plane` is computed as before.

    On explicit edges (an array `bins`, the views' case) the ions are gone through once, block
    by block on a thread pool (`lime_apt.analysis.interface.proxigram_one_pass`, issue #68);
    bit-identical to the passes of a bin count or the default edges. `cancel` is checked before
    every block there (`lime_apt.core.pairs.Cancelled`).
    """
    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)
    mult = np.asarray(mult)
    event = np.asarray(event)

    # In blocks of whole events (issue #51), as `concentration_proxigram`: over all ions at once,
    # the stacked coordinates and the float64 distances took 2.7 GiB for 65 million ions.
    blocks = proxigram_blocks(event, x.size)

    def block_ions(start, stop):
        """A block's distances, multiple-event mask and events, without the ions `ion_mask` leaves out."""
        if position is not None:
            distance = position(x[start:stop], y[start:stop], z[start:stop])
        else:
            distance = signed_distance_to_plane(x[start:stop], y[start:stop], z[start:stop], plane)
        multi, event_b = mult[start:stop] > 1, event[start:stop]
        if ion_mask is not None:
            keep = ion_mask(x[start:stop], y[start:stop], z[start:stop])
            distance, multi, event_b = distance[keep], multi[keep], event_b[keep]
        return distance, multi, event_b

    def distance_blocks():
        """Per block: the distances, the multiple-event mask and the events."""
        for start, stop in blocks:
            yield block_ions(start, stop)

    if bins is None:
        bins = default_proxigram_edges(d for d, _, _ in distance_blocks())

    if np.ndim(bins) == 1:
        # explicit edges (the views' case): one pass, on threads (issue #68)
        edges = np.histogram(np.zeros(0), bins=bins)[1]

        def block_values(start, stop):
            return block_ions(start, stop)

        n_ions, n_multi, fraction_err = proxigram_one_pass(blocks, block_values, edges, cancel=cancel)
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = n_multi / n_ions
        return MultiplicityProxigram(edges=edges, fraction=fraction, n_ions=n_ions, fraction_err=fraction_err)

    n_ions, edges = histogram_in_blocks(lambda: (d for d, _, _ in distance_blocks()), bins)
    n_multi, _ = histogram_in_blocks(lambda: (d[multi] for d, multi, _ in distance_blocks()), edges)

    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = n_multi / n_ions
    fraction_err = ratio_over_event_blocks(
        lambda: (
            (event_b, multi, None, histogram_bin_index(distance, edges))
            for distance, multi, event_b in distance_blocks()
        ),
        n_bins=edges.size - 1,
    ).ratio_err

    return MultiplicityProxigram(
        edges=edges, fraction=fraction, n_ions=n_ions, fraction_err=fraction_err
    )
