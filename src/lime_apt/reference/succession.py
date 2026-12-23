"""Reference: the successor matrix: which species follows which, how soon and how close.

Tab "Succession". Fast version: `lime_apt.analysis.succession.successor_matrix` (default version:
pairs of consecutive single events). Method: docs/user_guide.md#succession-method.

A pair is two consecutive events that are both single events: A, then B. A cell (A, B) of the
matrix holds, for all such pairs: their number, the mean gap between them, how often B came in
the very next pulse, and how often the two landed within 2 mm and 5 mm on the detector. Each is
set against a control.

Not here: the version over all events (`all_events=True`), the direction differences
(A -> B) - (B -> A) and the baseline over all cells; they use the same sums.
The fast version draws its random numbers per chunk of 1 049 000 events; up to that size this
file draws the same numbers and gives the same result for the same seed.
"""

import warnings

import numpy as np

TRIES = 6  # attempts to find a control partner that is neither of the two events of the pair


def normalized_gaps(pslep_of_event, window):
    """Gap before every event divided by the mean gap of the events at most `window` away.

    1 is the local average: a slow drift of the evaporation rate does not show as an effect.
    """
    n = pslep_of_event.size
    summed = np.concatenate([[0.0], np.cumsum(pslep_of_event, dtype=float)])
    k = np.arange(n)
    first, past_last = np.clip(k - window, 0, n), np.clip(k + window + 1, 0, n)
    local_mean = (summed[past_last] - summed[first]) / (past_last - first)
    return (pslep_of_event / local_mean).astype(np.float32)


def classes_of_single_events(species_of_event, is_single, species_names, min_singles):
    """Class number of every single event (-1 for a multiple event) and the class names.

    A species with at least `min_singles` single events is a class of its own, most frequent
    first; rarer ranged species together are "other", unranged ions (-1) "unranged", ambiguous ones (-2) "ambiguous".
    """
    n_species = len(species_names)
    species = np.where(species_of_event >= 0, species_of_event, np.where(species_of_event == -1, n_species, n_species + 1))
    singles_of_species = np.bincount(species[is_single], minlength=n_species + 2)
    own_class = [s for s in np.argsort(-singles_of_species[:n_species], kind="stable") if singles_of_species[s] >= min_singles]
    names = [species_names[s] for s in own_class]
    class_of_species = np.full(n_species + 2, -1)
    class_of_species[own_class] = np.arange(len(own_class))
    rare = [s for s in range(n_species) if singles_of_species[s] > 0 and s not in own_class]
    if rare:
        class_of_species[rare] = len(names)
        names.append("other")
    if singles_of_species[n_species] > 0:
        class_of_species[n_species] = len(names)
        names.append("unranged")
    if singles_of_species[n_species + 1] > 0:
        class_of_species[n_species + 1] = len(names)
        names.append("ambiguous")
    return np.where(is_single, class_of_species[species], -1), names


def pairs_of_single_events(order, event_class):
    """Slots k where the events `order[k]` and `order[k + 1]` are both single events, and those events."""
    earlier, later = order[:-1], order[1:]
    slot = np.flatnonzero((event_class[earlier] >= 0) & (event_class[later] >= 0))
    return slot, earlier[slot], later[slot]


def partner_distance(earlier, later, class_b, event_class, x, y, partner_window, rng):
    """Partner control: distance from A to a random single event of the class of B nearby in time.

    The partner is drawn from the events at most `partner_window` before or after A, and must be
    neither A nor B. How close A and some B from nearby land anyway: evaporation moves over the
    tip slowly, so events close in time are close on the detector whatever their species.
    NaN where no partner was found.
    """
    n_events = event_class.size
    distance = np.full(earlier.size, np.nan)
    lowest, highest = np.clip(earlier - partner_window, 0, n_events - 1), np.clip(earlier + partner_window, 0, n_events - 1)
    for c in range(event_class.max() + 1):
        events_of_class = np.flatnonzero(event_class == c)
        pair = np.flatnonzero(class_b == c)
        first = np.searchsorted(events_of_class, lowest[pair], side="left")
        n_candidates = np.searchsorted(events_of_class, highest[pair], side="right") - first
        searching = n_candidates > 0
        for _ in range(TRIES):
            s = np.flatnonzero(searching)
            if s.size == 0:
                break
            partner = events_of_class[first[s] + (rng.random(s.size) * n_candidates[s]).astype(int)]
            good = (partner != earlier[pair[s]]) & (partner != later[pair[s]])
            found, partner = pair[s[good]], partner[good]
            distance[found] = np.hypot(x[earlier[found]] - x[partner], y[earlier[found]] - y[partner])
            searching[s[good]] = False
    return distance


def successor_matrix(species_index, species_names, event, raw_pslep, det_x, det_y, *, min_singles=5000, window=500,
                     block=1000, n_controls=5, partner_window=500, n_bootstrap=200, seed=0):  # fmt: skip
    """The matrix: per quantity `value`, `control`, `excess`, `err` and `z`, each [class A, class B]."""
    event_size = np.bincount(event)
    first_ion = np.cumsum(event_size) - event_size
    n_events = event_size.size
    pslep = raw_pslep[first_ion]  # pulses since the event before
    gap_of_event = normalized_gaps(pslep, window)
    event_class, names = classes_of_single_events(species_index[first_ion], event_size == 1, species_names, min_singles)
    n_classes = len(names)
    x, y = det_x[first_ion].astype(float), det_y[first_ion].astype(float)

    def cell_sums(cell, weight, value=1.0):
        return np.bincount(cell, weights=weight * value, minlength=n_classes**2)

    # --- the data: events in their real order ---
    slot, earlier, later = pairs_of_single_events(np.arange(n_events), event_class)
    cell = event_class[earlier] * n_classes + event_class[later]
    gap = gap_of_event[slot + 1].astype(float)  # the gap between the two events of the pair
    in_next_pulse = pslep[slot + 1] == 1
    distance = np.hypot(x[earlier] - x[later], y[earlier] - y[later])
    control_distance = partner_distance(
        earlier, later, event_class[later], event_class, x, y, partner_window, np.random.default_rng([seed, 2, 0])
    )
    has_partner = np.isfinite(control_distance)

    def cell_values(weight):
        """The quantities of every cell when pair p counts `weight[p]` times."""
        count = cell_sums(cell, weight)
        with_partner = cell_sums(cell, weight, has_partner)
        with np.errstate(invalid="ignore", divide="ignore"):
            values = {"count": count, "gap": cell_sums(cell, weight, gap) / count, "next": cell_sums(cell, weight, in_next_pulse) / count}
            for name, limit in (("d_lt2", 2), ("d_lt5", 5)):
                close = cell_sums(cell, weight, has_partner & (distance < limit))
                partner_close = cell_sums(cell, weight, has_partner & (control_distance < limit))
                values[name] = cell_sums(cell, weight, distance < limit) / count
                values[name + " control"] = partner_close / with_partner  # P(partner closer than the limit)
                values[name + " excess"] = (close - partner_close) / with_partner  # same pairs, real minus partner
        return values

    observed = cell_values(np.ones(slot.size))

    # --- order control: the events shuffled within blocks of `block` events, the gaps left in their slots ---
    # A pair (A, B) of the shuffled order are two events that did not follow each other; the gap
    # it gets is the one of its slot. What remains is what the mix of species alone gives.
    runs = {"count": [], "gap": [], "next": []}
    for run in range(n_controls):
        key = np.random.default_rng([seed, 1, run, 0]).random(n_events)
        shuffled = np.lexsort((key, np.arange(n_events) // block))  # by block, within it at random
        s, a, b = pairs_of_single_events(shuffled, event_class)
        c = event_class[a] * n_classes + event_class[b]
        count = cell_sums(c, np.ones(s.size))
        with np.errstate(invalid="ignore", divide="ignore"):
            runs["count"].append(count)
            runs["gap"].append(cell_sums(c, gap_of_event[s + 1].astype(float)) / count)
            runs["next"].append(cell_sums(c, pslep[s + 1] == 1.0) / count)

    # --- errors: block bootstrap over the measurement ---
    # The slots are cut into blocks of consecutive slots. A replicate draws as many blocks as
    # there are, with replacement; a pair counts as often as its block was drawn.
    bootstrap_block = max(1000, -(-(n_events - 1) // 4096))
    n_blocks = -(-(n_events - 1) // bootstrap_block)
    rng = np.random.default_rng([seed, 3])
    replicates = []
    for _ in range(n_bootstrap):
        times_drawn = np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks)
        replicates.append(cell_values(times_drawn[slot // bootstrap_block].astype(float)))

    def variance(values):
        # A cell with fewer than two replicates (a small class, e.g. "ambiguous") has no spread: NaN.
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Degrees of freedom <= 0", category=RuntimeWarning)
            return np.nanvar(np.array(values), axis=0, ddof=1)

    result = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for name in ("count", "gap", "next"):  # against the order control; its own spread adds to the error
            control = np.nanmean(np.array(runs[name]), axis=0)
            err = np.sqrt(variance([r[name] for r in replicates]) + variance(runs[name]))
            result[name] = {"value": observed[name], "control": control, "excess": observed[name] - control, "err": err}
        for name in ("d_lt2", "d_lt5"):  # against the partner control, pair by pair
            err = np.sqrt(variance([r[name + " excess"] for r in replicates]))
            result[name] = {"value": observed[name], "control": observed[name + " control"], "excess": observed[name + " excess"], "err": err}
        for quantity in result.values():
            quantity["z"] = np.where(quantity["err"] > 0, quantity["excess"] / quantity["err"], np.nan)
            for part in quantity:
                quantity[part] = quantity[part].reshape(n_classes, n_classes)
    return {"class_names": names, **result}
