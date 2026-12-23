"""Local PME/PMI/concentration errors over events (follow-up to issue #31): the analytic error
of every bin must match the scatter of that bin's value over many simulated datasets.

Each simulated dataset draws a Poisson number of events. Every event has a position `u_e`
along one axis (0-10 nm) and a multiplicity whose chance of being > 1 rises with `u_e`; its
ions land at `u_e` plus a 0.3 nm spread, so the ions of one event usually share a 1 nm bin
but sometimes straddle two. Species are correlated within an event through a latent
per-event state, so a binomial error over ions is too small for them as well. Two anchor
ions (single-hit events at -0.5 and 10.5 nm) fix the data range, so every dataset gets the
same bin edges.

Tolerance as in `tests/test_multiplicity_errors.py`: with `N_REPEATS` datasets the scatter
itself is uncertain by about 3.5 %, `REL_TOL` is about three times that. The method's own
spread across seeds was measured beforehand (measurement script outside the repository); see docs/user_guide.md#statistics-local for the checks.
"""

import numpy as np
import pytest

from lime_apt.analysis.composition import (
    atomic_composition,
    mean_fragment_size,
    molecular_ion_fraction,
)
from lime_apt.analysis.event_ratio import histogram_bin_index, ratio_over_events
from lime_apt.analysis.interface import Plane, concentration_proxigram
from lime_apt.analysis.multiplicity import (
    multiplicity_profile_by_field,
    multiplicity_proxigram,
    multiplicity_volume,
)

N_REPEATS = 400
MEAN_EVENTS = 3000
REL_TOL = 0.12
EDGES = np.arange(-0.5, 11.0, 1.0)  # 11 bins of 1 nm, from the anchors' positions
INNER = slice(1, 10)  # bins well inside the data (the outer ones hold few events)
PLANE = Plane(
    centroid=np.zeros(3),
    normal=np.array([1.0, 0.0, 0.0]),
    rms_distance=0.0,
    singular_values=np.array([1.0, 1.0, 0.0]),
)
N_ATOMS = np.array([1, 3])  # species 0: A, species 1: AB2
COMPOSITION = [(("A", 1),), (("A", 1), ("B", 2))]


def _dataset(rng):
    n_events = rng.poisson(MEAN_EVENTS)
    u = rng.uniform(0.0, 10.0, n_events)
    multi = rng.random(n_events) < 0.15 + 0.05 * u
    size = np.where(multi, rng.choice([2, 3, 4], size=n_events), 1)
    size = np.r_[1, size, 1]  # the two anchors
    u = np.r_[-0.5, u, 10.5]
    mult = np.repeat(size, size)
    event = np.repeat(np.arange(size.size), size)
    x = np.clip(np.repeat(u, size) + rng.normal(0.0, 0.3, mult.size), -0.5, 10.5)
    x[0], x[-1] = -0.5, 10.5
    # Species correlated within an event: a latent per-event state sets the chance of the
    # molecular species 1; 10 % of the ions are unranged.
    prone = np.repeat(rng.random(size.size) < 0.5, size)
    species = (rng.random(mult.size) < np.where(prone, 0.7, 0.2)).astype(np.int64)
    species[rng.random(mult.size) < 0.1] = -1
    return x, mult, event, species


def _collect(seed):
    rng = np.random.default_rng(seed)
    out = {}

    def add(name, values, errors):
        vals, errs = out.setdefault(name, ([], []))
        vals.append(np.atleast_1d(values))
        errs.append(np.atleast_1d(errors))

    for _ in range(N_REPEATS):
        x, mult, event, species = _dataset(rng)
        zeros = np.zeros_like(x)
        profile = multiplicity_profile_by_field(x, mult, bin_width=1.0, event=event)
        assert np.allclose(profile.edges, EDGES)
        add("profile", profile.fraction, profile.fraction_err)
        proxigram = multiplicity_proxigram(x, zeros, zeros, mult, PLANE, bins=EDGES, event=event)
        add("proxigram", proxigram.fraction, proxigram.fraction_err)
        concentration = concentration_proxigram(
            x, zeros, zeros, species, 1, PLANE, bins=EDGES, event=event
        )
        add("concentration", concentration.fraction, concentration.fraction_err)
        volume = multiplicity_volume(x, zeros, zeros, mult, bin_size=1.0, event=event)
        add("volume", volume.pme_volume[:, 0, 0], volume.pme_err_volume[:, 0, 0])
        pmi = molecular_ion_fraction(species, N_ATOMS, event=event)
        add("pmi", pmi.fraction, pmi.fraction_err)
        add("n_molecular", pmi.n_molecular, pmi.n_molecular_err)
        fragment = mean_fragment_size(species, N_ATOMS, event=event)
        add("mean_fragment", fragment.mean, fragment.mean_err)
        atoms = atomic_composition(species, COMPOSITION, event=event)
        add("atom_fraction", atoms.atom_fraction[0], atoms.atom_fraction_err[0])
        # The binomial error over ions the local profile used before, for contrast.
        with np.errstate(divide="ignore", invalid="ignore"):
            add("binomial", profile.fraction, np.sqrt(profile.fraction * (1 - profile.fraction) / profile.n_ions))
    return {k: (np.array(v), np.array(e)) for k, (v, e) in out.items()}


def ratios(results, name):
    """Mean analytic error / scatter over datasets, per bin (bins inside the data only)."""
    values, errors = results[name]
    if values.shape[1] > 1:
        values, errors = values[:, INNER], errors[:, INNER]
    return np.nanmean(errors, axis=0) / np.nanstd(values, axis=0, ddof=1)


@pytest.fixture(scope="module")
def results():
    return _collect(seed=7)


@pytest.mark.parametrize(
    "name",
    ["profile", "proxigram", "concentration", "volume", "pmi", "n_molecular", "mean_fragment", "atom_fraction"],
)
def test_analytic_error_matches_the_scatter_in_every_bin(results, name):
    per_bin = ratios(results, name)
    assert np.all(np.abs(per_bin - 1.0) < REL_TOL), f"{name}: analytic / scatter per bin = {np.round(per_bin, 3)}"


def test_the_binomial_error_over_ions_does_not(results):
    # Too small by about 20 % on average over the bins (per bin 0.72-0.89 with this seed).
    assert np.mean(ratios(results, "binomial")) < 1.0 - REL_TOL


def test_profile_proxigram_and_volume_agree_where_they_bin_the_same_ions(results):
    """All three bin the same ions into the same 1 nm bins here, so they must agree exactly."""
    profile, proxigram, volume = (results[k] for k in ("profile", "proxigram", "volume"))
    for other in (proxigram, volume):
        np.testing.assert_allclose(other[0], profile[0], equal_nan=True)
        np.testing.assert_allclose(other[1], profile[1], equal_nan=True)


def test_histogram_bin_index_reproduces_np_histogram():
    rng = np.random.default_rng(0)
    values = np.r_[rng.normal(0, 2, 1000), -10.0, 10.0, 3.0, np.nan]
    edges = np.linspace(-3.0, 3.0, 13)
    index = histogram_bin_index(values, edges)
    counts = np.bincount(index[index >= 0], minlength=edges.size - 1)
    np.testing.assert_array_equal(counts, np.histogram(values[np.isfinite(values)], edges)[0])


def test_ratio_over_events_counts_only_the_ions_of_an_event_in_the_bin():
    # Event 0 has one ion in each bin; event 1 two ions in bin 0; event 2 one ion in bin 1.
    event = np.array([0, 0, 1, 1, 2])
    z = np.array([1, 1, 0, 1, 0])
    b = np.array([0, 1, 0, 0, 1])
    r = ratio_over_events(event, z, bin_index=b, n_bins=2)
    np.testing.assert_array_equal(r.n_events, [2, 2])
    np.testing.assert_allclose(r.ratio, [2 / 3, 1 / 2])
    # bin0: event 0 (1 of 1), event 1 (1 of 2): residuals 1/3, -1/3 -> Var = 2 * 2/9 / 9.
    # bin1: event 0 (1 of 1), event 2 (0 of 1): residuals 1/2, -1/2 -> Var = 2 * 1/2 / 4.
    np.testing.assert_allclose(r.ratio_err, [np.sqrt(4 / 81), 0.5])
    np.testing.assert_allclose(r.numerator_err, [np.sqrt(2), 1.0])
