"""Several quantities over one distance in one pass over the ions (issue #148): the local PME, the
concentration of any ranged ions and the atomic composition of any elements, decomposed from the
ions as the Composition tab decomposes them.

A *quantity* (`Quantity`) is one of:

- `PME`: the fraction of the ions in a bin that come from multiple events, over all ions taken into
  account -- `lime_apt.analysis.multiplicity.MultiplicityProxigram`;
- `ION`: the share of one species among the *ranged* ions of a bin (`species_index >= 0`, unranged
  and ambiguous ions left out, as everywhere) -- `lime_apt.analysis.interface.ConcentrationProxigram`;
- `ELEMENT`: one element's share of the atoms of the ranged ions of a bin, every ranged ion
  contributing the atoms of its species' formula (`lime_apt.analysis.composition.element_atoms`, the
  decomposition `atomic_composition` uses for the whole dataset) -- `ElementProxigram`.

The error of every quantity is the ratio estimator over events
(`lime_apt.analysis.event_ratio`), each event contributing only its ions in the bin: for PME and an
ion the one of `multiplicity_proxigram`/`concentration_proxigram`, for an element the one of
`atomic_composition` (numerator: the element's atoms of the event's ranged ions in the bin,
denominator: all their atoms), restricted to the bin.

Each curve is bit for bit what a pass of its own gives: the same blocks of whole events
(`proxigram_blocks`), per block the same ions, histograms and (bin, event) groups as
`proxigram_one_pass`/`isosurface._feature_proxigrams`, added up in block order
(`event_ratio.ratios_in_blocks`). Arrays in, arrays out; no Qt here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from lime_apt.analysis.composition import element_atoms
from lime_apt.analysis.event_ratio import _groups, histogram_bin_index, ratios_in_blocks
from lime_apt.analysis.interface import (
    ConcentrationProxigram,
    Plane,
    proxigram_blocks,
    signed_distance_to_plane,
)
from lime_apt.analysis.isosurface import proxigram_bytes_per_ion
from lime_apt.analysis.multiplicity import MultiplicityProxigram

PME = "pme"
ION = "ion"
ELEMENT = "element"
KINDS = (PME, ION, ELEMENT)


@dataclass(frozen=True)
class Quantity:
    """One quantity of a proxigram: `kind` (`PME`, `ION`, `ELEMENT`) and, for an ion, the species
    index (`species_index`'s values), for an element its column of `Decomposition.atoms`."""

    kind: str
    index: int = -1

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown quantity {self.kind!r}")
        if self.kind != PME and self.index < 0:
            raise ValueError(f"a quantity {self.kind!r} needs an index")


@dataclass(frozen=True)
class Decomposition:
    """The species' elements (`lime_apt.analysis.composition.element_atoms`): `elements` sorted by
    symbol, `atoms[s, e]` the atoms of element `e` in one ion of species `s`."""

    elements: list[str]
    atoms: np.ndarray


def decomposition_of(species_composition) -> Decomposition:
    """The decomposition of the species of a range file (`RrngData.species_composition`) into their
    elements: the one the Composition tab uses (`element_atoms`, `atomic_composition`)."""
    elements, atoms = element_atoms(species_composition)
    return Decomposition(elements, atoms)


@dataclass
class ElementProxigram:
    """One element's atomic fraction over a distance (issue #148). `edges` as for the other
    proxigrams; `atoms[k]` the element's atoms in the ranged ions of bin `k`, `n_atoms[k]` all their
    atoms (integers, the Composition tab's `atom_counts` restricted to the bin); `fraction` their
    ratio (NaN without atoms); `n_ions[k]` the ranged ions of the bin (for "Minimum ions per bin");
    `fraction_err` the error over events, as `atomic_composition.atom_fraction_err` for the ions of
    the bin, NaN for fewer than two contributing events."""

    edges: np.ndarray
    fraction: np.ndarray
    n_ions: np.ndarray
    fraction_err: np.ndarray
    atoms: np.ndarray
    n_atoms: np.ndarray


Proxigram = MultiplicityProxigram | ConcentrationProxigram | ElementProxigram


def check_inputs(quantities: Sequence[Quantity], species_index, decomposition) -> None:
    """Raise ValueError when an ion or element quantity lacks the species or the decomposition."""
    if any(q.kind != PME for q in quantities) and species_index is None:
        raise ValueError("an ion or element quantity needs the species of the ions")
    if any(q.kind == ELEMENT for q in quantities) and decomposition is None:
        raise ValueError("an element quantity needs the decomposition of the species")


class _Curves:
    """Per block, the groups and histograms of every quantity on the ions taken into account."""

    def __init__(self, quantities, mult, species_index, decomposition, edges) -> None:
        self.quantities = list(quantities)
        self.mult = None if mult is None else np.asarray(mult)
        self.species = None if species_index is None else np.asarray(species_index)
        self.edges = edges
        self.n_bins = edges.size - 1
        self.elements = any(q.kind == ELEMENT for q in self.quantities)
        if self.elements:
            self.atoms = np.asarray(decomposition.atoms, dtype=np.int64)
            self.atoms_f = self.atoms.astype(np.float64)
            self.atoms_total = self.atoms_f.sum(axis=1)  # as `atomic_composition`

    def block(self, d, keep, event, start, stop, with_histograms):
        """`(groups, histograms)` of the block start:stop, `d` its ions' distances, `keep` which of
        them are taken into account (None: all), `event` their events. `histograms` (only
        `with_histograms`) per quantity: `(n_ions, n_numerator)` for PME and an ion; for the
        elements, once for all, the ranged ions per bin and species (`counts`, last entry)."""
        groups, histograms = [], []
        ranged = None
        counts = None
        for q in self.quantities:
            if q.kind == PME:
                mult = self.mult[start:stop]
                if keep is None:
                    values, selected, ions_event = d, mult > 1, event
                else:
                    values, selected, ions_event = d[keep], mult[keep] > 1, event[keep]
                groups.append(_groups(np.asarray(ions_event), selected, None, histogram_bin_index(values, self.edges), self.n_bins))
                if with_histograms:
                    histograms.append((np.histogram(values, bins=self.edges)[0], np.histogram(values[selected], bins=self.edges)[0]))
                continue
            if ranged is None:
                species = self.species[start:stop]
                in_range = species >= 0
                if keep is not None:
                    in_range &= keep
                ranged = (d[in_range], species[in_range], event[in_range])
                ranged_bin = histogram_bin_index(ranged[0], self.edges)
            values, species_r, event_r = ranged
            if q.kind == ION:
                selected = species_r == q.index
                groups.append(_groups(np.asarray(event_r), selected, None, ranged_bin, self.n_bins))
                if with_histograms:
                    histograms.append((np.histogram(values, bins=self.edges)[0], np.histogram(values[selected], bins=self.edges)[0]))
                continue
            numerator = self.atoms_f[species_r, q.index]
            groups.append(_groups(np.asarray(event_r), numerator, self.atoms_total[species_r], ranged_bin, self.n_bins))
            if with_histograms and counts is None:
                n_species = self.atoms.shape[0]
                inside = ranged_bin >= 0
                counts = np.bincount(
                    ranged_bin[inside] * n_species + species_r[inside], minlength=self.n_bins * n_species
                ).reshape(self.n_bins, n_species)
            if with_histograms:
                histograms.append(None)
        if with_histograms:
            histograms.append(counts)
        return groups, histograms

    def results(self, ratios, extras) -> list[Proxigram]:
        """The proxigram of every quantity from the blocks' ratios and histograms in block order."""
        edges = self.edges
        empty = np.histogram(np.zeros(0), bins=edges)[0]
        counts = None
        for histograms in extras:
            if histograms[-1] is not None:
                counts = histograms[-1] if counts is None else counts + histograms[-1]
        out = []
        for k, (q, ratio) in enumerate(zip(self.quantities, ratios, strict=True)):
            if q.kind == ELEMENT:
                per_bin = counts if counts is not None else np.zeros((self.n_bins, self.atoms.shape[0]), np.int64)
                atom_counts = per_bin @ self.atoms  # the Composition tab's `ion_counts @ atoms_of`, per bin
                atoms = atom_counts[:, q.index]
                n_atoms = atom_counts.sum(axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    fraction = atoms / n_atoms
                out.append(ElementProxigram(
                    edges=edges, fraction=fraction, n_ions=per_bin.sum(axis=1), fraction_err=ratio.ratio_err,
                    atoms=atoms, n_atoms=n_atoms,
                ))  # fmt: skip
                continue
            n_all = n_numerator = None
            for histograms in extras:  # in block order, as `proxigram_one_pass` adds them
                h_all, h_numerator = histograms[k]
                n_all = h_all if n_all is None else n_all + h_all
                n_numerator = h_numerator if n_numerator is None else n_numerator + h_numerator
            if n_all is None:
                n_all = n_numerator = empty
            with np.errstate(divide="ignore", invalid="ignore"):
                fraction = n_numerator / n_all
            kind = MultiplicityProxigram if q.kind == PME else ConcentrationProxigram
            out.append(kind(edges=edges, fraction=fraction, n_ions=n_all, fraction_err=ratio.ratio_err))
        return out


def curve_builder(quantities, mult, species_index, decomposition, edges) -> _Curves:
    """What computes the curves of `quantities` block by block on `edges` and puts them together
    (`_Curves.block`, `_Curves.results`), for `quantity_proxigrams` and
    `lime_apt.analysis.isosurface.feature_quantity_proxigrams`."""
    return _Curves(quantities, mult, species_index, decomposition, edges)


def quantity_proxigrams(
    x, y, z, mult, species_index, quantities: Sequence[Quantity], plane: Plane | None, edges, *, event,
    decomposition: Decomposition | None = None, ion_mask=None, position=None, cancel=None, n_threads=None,
) -> list[Proxigram]:  # fmt: skip
    """The proxigram of every quantity in `quantities` over the signed distance to `plane`, on the
    explicit `edges`, in one pass over the ions. `mult` for `PME`, `species_index`
    (`assign_species`, `on_overlap="mark"`) for an ion or element, `decomposition` for an element.
    `ion_mask` and `position` as for `lime_apt.analysis.multiplicity.multiplicity_proxigram`: the
    ions left out altogether, and the position that replaces the distance to `plane` (the cylinder
    profile, issue #127). Each curve bit for bit as `multiplicity_proxigram`/`concentration_proxigram`
    on the same edges give it (see the module docstring)."""
    quantities = list(quantities)
    check_inputs(quantities, species_index, decomposition)
    x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
    event = np.asarray(event)
    edges = np.histogram(np.zeros(0), bins=edges)[1]
    curves = _Curves(quantities, mult, species_index, decomposition, edges)
    blocks = proxigram_blocks(event, x.size)

    def block_curves(start, stop, first):
        bx, by, bz = x[start:stop], y[start:stop], z[start:stop]
        d = position(bx, by, bz) if position is not None else signed_distance_to_plane(bx, by, bz, plane)
        keep = ion_mask(bx, by, bz) if ion_mask is not None else None
        groups, histograms = curves.block(d, keep, event[start:stop], start, stop, first)
        return groups, histograms

    if not quantities:
        return []
    n_curves = len(quantities)
    ratios, extras = ratios_in_blocks(
        blocks, block_curves, [edges.size - 1] * n_curves, bytes_per_ion=proxigram_bytes_per_ion(n_curves),
        n_threads=n_threads, cancel=cancel, purpose="proxigram",
    )  # fmt: skip
    return curves.results(ratios, extras)
