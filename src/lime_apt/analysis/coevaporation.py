"""Co-evaporation analysis: observed vs. multinomial-expected species combinations."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np
from scipy.special import gammaincc

from lime_apt.core.number_format import format_number

_MAX_COMBINATORIAL_SPACE = 2_000_000


@dataclass
class CoevaporationAnalysis:
    """Observed vs. multinomial-expected species combinations for one multiplicity.

    `combinations[k]` is the `k`-th combination's `multiplicity` species
    indices, sorted ascending — a canonical, order-independent multiset
    representation (`include_unranged=True` uses `n_species` itself as the
    "unranged" pseudo-species index and `n_species + 1` as the "ambiguous" one;
    see `coevaporation_analysis`).
    `observed[k]`/`expected[k]` are its observed and multinomial-expected
    event counts.

    `residual[k] = (observed[k] - expected[k]) / sqrt(expected[k] * (1 -
    p[k]))`, where `p[k]` is the combination's multinomial probability. The
    `(1 - p)` factor matters because these cells are not independent
    Poisson counts: they are the margins of one multinomial draw of
    `n_events` events, coupled through the fixed total. Each cell's exact
    marginal distribution is Binomial(n_events, p), with variance
    `n_events * p * (1 - p) = expected * (1 - p)` — never larger than the
    naive Poisson variance `expected`, and substantially smaller for a
    common combination (`p` not small). Dividing by the naive Poisson
    `sqrt(expected)` instead therefore *understates* how significant a
    deviation at a common combination really is; `(1 - p)` corrects for
    that (this is the "standardized residual" of the user guide, not the
    naive Pearson residual `(O-E)/sqrt(E)`). It does not account for `p`
    being estimated from the same data, as the adjusted residual of
    Haberman 1973 does, so its spread under the null hypothesis is below 1.

    `enrichment[k] = observed[k] / expected[k]`.

    Combinations with neither an observed event nor an expected count of
    at least `min_expected` are dropped from all of the above; `n_dropped`
    and `dropped_expected` are their count and summed expected count.

    `chi2` is the goodness-of-fit statistic `sum((observed - expected)**2
    / expected)` over the kept cells; `p_value` its upper-tail probability
    under a chi-squared distribution with `df` degrees of freedom. `df` is
    `n_cells - 1 - (n_categories - 1)`, not the more familiar `n_cells - 1`:
    the per-species proportions the expectation is built from are
    themselves *estimated from this same ion population*, not supplied
    independently, and each estimated free parameter (`n_categories - 1`
    of them — one fewer than the category count, since the proportions are
    constrained to sum to 1) costs one further degree of freedom, the
    standard correction for a chi-squared test whose expected frequencies
    depend on parameters fit to the same data. `p_value` is `NaN` when
    `df <= 0` (more kept cells needed than categories to estimate before
    the test is meaningful at all).

    Neither `chi2` nor `p_value` is the headline result here. At the event
    counts typical of this dataset — tens of thousands to hundreds of
    thousands of events per multiplicity class — the goodness-of-fit test
    rejects the null hypothesis almost regardless of what the data looks
    like: with that much statistical power, even a tiny, practically
    irrelevant systematic deviation becomes overwhelmingly significant.
    Worse, the null hypothesis is false for a trivial reason before any
    real physics is even considered: the ions of one event come from one
    small spot on the specimen, and local composition simply varies across the
    specimen — that alone produces a correlation between an event's ions, with
    no dissociation or genuine co-evaporation effect required. A rejected
    null hypothesis is therefore close to guaranteed and uninformative by
    itself; `p_value` and `chi2` are reported for completeness, but
    `residual` and `enrichment`, cell by cell, are what to actually read.

    `chi2_per_event = chi2 / n_events` is included as an effect size for
    this reason: unlike `chi2` itself (and unlike `p_value`, which
    collapses towards 0 as event count grows for any fixed nonzero effect),
    it does not grow with sample size — the same underlying deviation
    pattern gives roughly the same `chi2_per_event` whether measured from
    ten thousand events or ten million, so it is what actually supports
    comparing the *size* of an effect across datasets or multiplicities,
    where `chi2`/`p_value` alone would not.

    This project deliberately does not port the co-evaporation error
    calculation of EPOSA's `dataEvaluation 'CoevaporationAnalysis'` (legacy
    MATLAB application): there, `S1`/`S2` are the
    *standard deviation of the combination counts across the whole
    combination set* — how unevenly populated the combinations are
    relative to each other — not an uncertainty on any one combination's
    count, yet are used exactly that way; on top of that, they are
    computed as fractions of each combination's own count (relative) and
    then plotted as if they were absolute error bars, off by a further
    factor of that count. `residual` and `chi2`/`p_value` here are
    computed from Poisson/multinomial counting statistics instead.
    """

    combinations: np.ndarray
    observed: np.ndarray
    expected: np.ndarray
    residual: np.ndarray
    enrichment: np.ndarray
    n_dropped: int
    dropped_expected: float
    chi2: float
    df: int
    p_value: float
    chi2_per_event: float


def coevaporation_analysis(
    species_index: np.ndarray,
    mult: np.ndarray,
    event: np.ndarray,
    n_species: int,
    multiplicity: int,
    include_unranged: bool = False,
    min_expected: float = 1.0,
) -> CoevaporationAnalysis:
    """Observed vs. multinomial-expected species combinations for events of `multiplicity`.

    `species_index` (as from `lime_apt.io.rrng.assign_species`),
    `mult` and `event` are the full per-ion arrays. For every event with
    `multiplicity` ions, its sorted species multiset is one combination;
    combinations are counted (`observed`) and compared against the
    multinomial expectation built from the per-species proportions among
    the *same* ion population (see `CoevaporationAnalysis`).

    This replaces the hypergeometric expectation of EPOSA's
    `expected_multiplicity.m` (legacy MATLAB application; `nchoosek`-product
    over the finite ion pool), which overflows at
    realistic multiplicities. The multinomial approximation — drawing with
    replacement, i.e. treating species proportions as fixed rather than
    depleting a finite pool — is not exact, but the finite-population
    correction it omits is negligible at the ion pool sizes here (tens of
    thousands to millions of ions per multiplicity class): the
    hypergeometric-to-multinomial gap scales with the sampling fraction
    `multiplicity / pool_size`, a tiny fraction of a percent for such
    pools. Probabilities are computed as log-probabilities via
    `math.lgamma`, so the multinomial coefficient doesn't overflow the way
    an `nchoosek` product does at higher multiplicities.

    `include_unranged` controls how ions with `species_index < 0`
    are handled: if `True`, unranged ions (-1) count as their own
    pseudo-species with index `n_species`, and ambiguous ions (-2, covered
    by the ranges of several species) as another one with index
    `n_species + 1`, which exists only when an ion of the selected events is
    ambiguous (issue #85); if `False` (default), any
    *event* containing an unranged or ambiguous ion is dropped from the analysis entirely —
    not just that one ion, since a partial combination would misrepresent
    the event's true multiplicity-`multiplicity` composition.

    Only combinations that are either observed or reach `min_expected` in
    expectation are returned; see `CoevaporationAnalysis` for the dropped
    ones' summary. Finding which *unobserved* combinations clear the
    threshold requires enumerating the full space of `multiplicity`-sized
    species multisets (`n_categories + multiplicity - 1` choose
    `multiplicity`, `n_categories` being `n_species` or `n_species + 1`),
    so this function raises rather than silently run a long time when that
    space exceeds 2,000,000 — co-evaporation analysis is only practical at
    modest multiplicities in the first place, since event counts at high
    multiplicity are usually too low to say anything meaningful anyway.
    """
    species_index = np.asarray(species_index)
    mult = np.asarray(mult)
    event = np.asarray(event)
    if not (species_index.size == mult.size == event.size):
        raise ValueError("species_index, mult and event must have the same length")
    if multiplicity < 1:
        raise ValueError("multiplicity must be >= 1")

    selected = mult == multiplicity
    sp = species_index[selected]
    ev = event[selected]

    unranged = sp < 0
    if include_unranged:
        ambiguous = sp < -1
        sp = np.where(unranged, np.where(ambiguous, n_species + 1, n_species), sp)
        n_categories = n_species + 2 if np.any(ambiguous) else n_species + 1
    else:
        if np.any(unranged):
            bad_events = np.unique(ev[unranged])
            keep = ~np.isin(ev, bad_events)
            sp = sp[keep]
            ev = ev[keep]
        n_categories = n_species

    n_ions = sp.size
    if n_ions == 0:
        raise ValueError("no complete events of the given multiplicity remain")
    if n_ions % multiplicity != 0:
        raise ValueError(
            "selected ions do not evenly divide into events of the given multiplicity"
        )
    n_events = n_ions // multiplicity

    space_size = math.comb(n_categories + multiplicity - 1, multiplicity)
    if space_size > _MAX_COMBINATORIAL_SPACE:
        raise ValueError(
            f"combinatorial space too large to enumerate ({format_number(space_size, grouped=True)} multisets "
            f"for {n_categories} species at multiplicity {multiplicity}); "
            "coevaporation_analysis is only practical for modest multiplicities/species counts"
        )

    combos = sp.reshape(n_events, multiplicity)
    combos.sort(axis=1)

    observed_combos, observed_counts = np.unique(combos, axis=0, return_counts=True)
    observed_by_key = {
        tuple(c.tolist()): int(n) for c, n in zip(observed_combos, observed_counts)
    }

    counts_per_species = np.bincount(sp, minlength=n_categories)
    p_species = counts_per_species / n_ions
    with np.errstate(divide="ignore"):
        log_p_species = np.log(p_species)  # -inf where p_species == 0, handled below

    log_mult_fact = math.lgamma(multiplicity + 1)

    kept_combos: list[tuple[int, ...]] = []
    observed_list: list[int] = []
    expected_list: list[float] = []
    p_list: list[float] = []
    n_dropped = 0
    dropped_expected = 0.0

    for combo in combinations_with_replacement(range(n_categories), multiplicity):
        counts = Counter(combo)
        log_multinomial_coeff = log_mult_fact - sum(
            math.lgamma(c + 1) for c in counts.values()
        )
        log_p_term = sum(c * log_p_species[s] for s, c in counts.items())
        p = math.exp(log_multinomial_coeff + log_p_term)  # exp(-inf) == 0.0, no error

        expected = p * n_events
        observed = observed_by_key.get(combo, 0)

        if observed > 0 or expected >= min_expected:
            kept_combos.append(combo)
            observed_list.append(observed)
            expected_list.append(expected)
            p_list.append(p)
        else:
            n_dropped += 1
            dropped_expected += expected

    combinations_arr = np.array(kept_combos, dtype=np.int64)
    observed_arr = np.array(observed_list, dtype=np.int64)
    expected_arr = np.array(expected_list, dtype=np.float64)
    p_arr = np.array(p_list, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        residual = (observed_arr - expected_arr) / np.sqrt(expected_arr * (1 - p_arr))
        enrichment = observed_arr / expected_arr

    n_cells = combinations_arr.shape[0]
    chi2_stat = float(np.sum((observed_arr - expected_arr) ** 2 / expected_arr))
    df = n_cells - 1 - (n_categories - 1)
    # chi-squared survival function = regularized upper incomplete gamma
    # Q(df/2, chi2/2); scipy.special (not scipy.stats, which pulls in
    # scipy.optimize's HiGHS solver and its native DLL) is enough for this.
    p_value = float(gammaincc(df / 2, chi2_stat / 2)) if df > 0 else float("nan")
    chi2_per_event = chi2_stat / n_events

    return CoevaporationAnalysis(
        combinations=combinations_arr,
        observed=observed_arr,
        expected=expected_arr,
        residual=residual,
        enrichment=enrichment,
        n_dropped=n_dropped,
        dropped_expected=dropped_expected,
        chi2=chi2_stat,
        df=df,
        p_value=p_value,
        chi2_per_event=chi2_per_event,
    )
