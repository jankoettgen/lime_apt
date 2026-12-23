"""Reference: the ion pairs of an event and their event-mixing control.

Not a tab of its own. The Saxey, pair correlation and dead-time references build on it.
Fast version: `lime_apt.core.pairs.event_pairs` and `EventMixingControl`.
Method: docs/user_guide.md#pair-correlation-method ("Control D").

`event` is the per-ion event number (0, 0, 1, 2, 2, 2, ...): ions of one pulse share it and
are stored one after the other.
"""

import numpy as np


def pairs_within_events(event):
    """Every pair of ions `(i, j)`, `i < j`, that belongs to the same event.

    An event of m ions gives m (m - 1) / 2 pairs. The pairs are listed by their gap `j - i`
    (all neighbors first, then all with one ion in between, ...), as the fast version does;
    the order matters only for the random draws of the control below.
    """
    event = np.asarray(event)
    largest_event = np.bincount(event).max() if event.size else 0
    i_parts, j_parts = [], []
    for gap in range(1, largest_event):
        i = np.flatnonzero(event[:-gap] == event[gap:])  # ion i and ion i + gap share an event
        i_parts.append(i)
        j_parts.append(i + gap)
    if not i_parts:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    return np.concatenate(i_parts), np.concatenate(j_parts)


def draw_partner_events(event_size, window, rng):
    """For every multiple event one other event of the same multiplicity, or -1.

    The multiple events (two or more ions) are numbered in time order. A candidate is an event
    of the same multiplicity whose number in that list differs by at most `window`; the partner
    is drawn uniformly from the candidates. No candidate: -1.
    """
    partner = np.full(event_size.size, -1)
    multiple_events = np.flatnonzero(event_size >= 2)
    for m in np.unique(event_size[multiple_events]):
        position = np.flatnonzero(event_size[multiple_events] == m)  # numbers in the list of multiples
        for own, at in enumerate(position):
            first = np.searchsorted(position, at - window, side="left")
            last = np.searchsorted(position, at + window, side="right")  # one past the last candidate
            n_candidates = last - first - 1  # the event itself is not a candidate
            if n_candidates > 0:
                pick = first + rng.integers(0, n_candidates)
                if pick >= own:
                    pick += 1  # step over the event itself
                partner[multiple_events[at]] = multiple_events[position[pick]]
    return partner


def mixed_pairs(event, i, window, mixes, seed):
    """The event-mixing control for the real pairs whose first ions are `i`.

    Per mix and per real pair: a random ion of the pair's event joined with a random ion of that
    event's partner. Two ions of different pulses never flew together, so whatever the control
    shows is not a correlation between the ions of one event (methods 5.1).

    Returns `used` (per real pair: its event has a partner; the others are left out of the real
    distribution too), the number of events without a partner, and one `(a, b)` per mix.
    """
    event = np.asarray(event)
    event_size = np.bincount(event)
    first_ion = np.cumsum(event_size) - event_size
    pair_event = event[i]
    rng = np.random.default_rng(seed)
    control = []
    for _ in range(mixes):
        partner = draw_partner_events(event_size, window, rng)
        used = partner[pair_event] >= 0
        own, other = pair_event[used], partner[pair_event][used]
        a = first_ion[own] + rng.integers(0, event_size[own])
        b = first_ion[other] + rng.integers(0, event_size[other])
        control.append((a, b))
    # Whether an event has a partner depends on the window and the multiplicities only, not on
    # the draw: `used` is the same in every mix.
    n_without_partner = np.unique(pair_event[~used]).size
    return used, n_without_partner, control
