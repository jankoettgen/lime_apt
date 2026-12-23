"""Reference: excess pairs on the decay tracks of each channel.

Tab "Saxey correlation", section "Decay channels". Fast version:
`lime_apt.analysis.dissociation.decay_channel_excess`. Method: docs/user_guide.md#saxey-excess.

All in ln(m/n), distances in units of F = FWHM/m. Every pair of ions of an event, and every pair
of the event-mixing control, is compared with every isotopologue track of every channel, both
ways round; it goes to the nearest node, else to the nearest parent end, else to the band or the
side bands of the nearest track. The excess is real minus scaled control pairs, summed per group
of events for the error.
"""

import numpy as np

from lime_apt.reference.pairs import mixed_pairs

BAND, SIDE_BAND, NODE_RADIUS, PARENT_RADIUS, VETO = 1.0, (1.5, 2.5), 3.0, 3.0, 1.0
ALPHA_BINS, MIN_ACCEPTANCE = 12, 0.5


def track_point(m_a, q_a, m_b, q_b, alpha):
    """ln of where both fragments land when the parent (m_a + m_b, q_a + q_b) splits at alpha:

    (m/n)_i = m_i / ((m_i / M) n (1 - alpha) + q_i alpha)   (methods 5.7.1)
    """
    parent, n = m_a + m_b, q_a + q_b
    x = m_a / ((m_a / parent) * n * (1 - alpha) + q_a * alpha)
    y = m_b / ((m_b / parent) * n * (1 - alpha) + q_b * alpha)
    return np.log(x), np.log(y)


def nearest_on_track(lx, ly, m_a, q_a, m_b, q_b):
    """Distance and alpha of the nearest point on one track (three candidates, as the study).

    alpha_x lands fragment a on the pair's x, alpha_y fragment b on its y; on a locally straight
    track the foot point lies between them, dividing that stretch in the ratio of the squared
    offsets. The nearest of the three (alpha clipped to 0 ... 1) is taken.
    """
    parent, n = m_a + m_b, q_a + q_b
    ax = np.clip((1.0 / np.exp(lx) - n / parent) / (q_a / m_a - n / parent), 0.0, 1.0)
    ay = np.clip((1.0 / np.exp(ly) - n / parent) / (q_b / m_b - n / parent), 0.0, 1.0)
    _, ly_at_ax = track_point(m_a, q_a, m_b, q_b, ax)
    lx_at_ay, _ = track_point(m_a, q_a, m_b, q_b, ay)
    a2 = (ly - ly_at_ax) ** 2
    b2 = (lx - lx_at_ay) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        af = np.where(a2 + b2 > 0, ax + a2 / (a2 + b2) * (ay - ax), ax)
    best_d = np.full(lx.shape, np.inf)
    best_alpha = np.zeros(lx.shape)
    for alpha in (ax, ay, np.clip(af, 0.0, 1.0)):
        px, py = track_point(m_a, q_a, m_b, q_b, alpha)
        d = np.hypot(lx - px, ly - py)
        better = d < best_d
        best_d = np.where(better, d, best_d)
        best_alpha = np.where(better, alpha, best_alpha)
    return best_d, best_alpha


def nearest_features(lx, ly, channels):
    """Per pair and per kind (node, parent end, track): distance to the nearest one over all
    channels, isotopologues and both orientations, its channel index, and the track's alpha."""
    best = {kind: (np.full(lx.size, np.inf), np.full(lx.size, -1)) for kind in ("node", "parent", "track")}
    track_alpha = np.full(lx.size, np.nan)
    for c, ch in enumerate(channels):
        if ch.degenerate:
            continue
        q_a, q_b = ch.fragment_a.charge, ch.fragment_b.charge
        for x, y in ((lx, ly), (ly, lx)):  # the pair both ways round
            for m_a, m_b in zip(ch.track_mass_a, ch.track_mass_b):
                node_x, node_y = np.log(m_a / q_a), np.log(m_b / q_b)
                parent = np.log((m_a + m_b) / (q_a + q_b))
                d_track, alpha = nearest_on_track(x, y, m_a, q_a, m_b, q_b)
                for kind, d in (
                    ("node", np.hypot(x - node_x, y - node_y)),
                    ("parent", np.hypot(x - parent, y - parent)),
                    ("track", d_track),
                ):
                    dist, chan = best[kind]
                    better = d < dist
                    dist[better] = d[better]
                    chan[better] = c
                    if kind == "track":
                        track_alpha[better] = alpha[better]
    return best, track_alpha


def ranges_in_log(ranges, rel_fwhm, margin):
    """Every range widened by `margin` F on both sides, in ln(m/n)."""
    return [(np.log(lo) - margin * rel_fwhm, np.log(hi) + margin * rel_fwhm) for lo, hi in zip(ranges.range_lower, ranges.range_upper)]


def inside_any(v, intervals):
    inside = np.zeros(v.shape, bool)
    for lo, hi in intervals:
        inside |= (v >= lo) & (v <= hi)
    return inside


def bin_edges_and_acceptance(channel, rel_fwhm, veto):
    """Alpha bin edges from the parent-end circle to the node circle (main isotopologue), and per
    bin the abundance-weighted fraction of the track centre lines outside the veto."""
    k = int(np.argmax(channel.track_weight))
    m_a, m_b = channel.track_mass_a[k], channel.track_mass_b[k]
    q_a, q_b = channel.fragment_a.charge, channel.fragment_b.charge
    grid = np.linspace(0.0, 1.0, 20001)
    px, py = track_point(m_a, q_a, m_b, q_b, grid)
    outside_node = np.flatnonzero(np.hypot(px - np.log(m_a / q_a), py - np.log(m_b / q_b)) > NODE_RADIUS * rel_fwhm)
    parent = np.log((m_a + m_b) / (q_a + q_b))
    outside_parent = np.flatnonzero(np.hypot(px - parent, py - parent) > PARENT_RADIUS * rel_fwhm)
    alpha_hi = grid[outside_node.max()] if outside_node.size else 0.0
    alpha_lo = grid[outside_parent.min()] if outside_parent.size else 1.0
    edges = np.linspace(alpha_lo, alpha_hi, ALPHA_BINS + 1)
    acceptance = np.zeros(ALPHA_BINS)
    for b in range(ALPHA_BINS):
        alpha = np.linspace(edges[b], edges[b + 1], 60)
        for m_a, m_b, w in zip(channel.track_mass_a, channel.track_mass_b, channel.track_weight):
            px, py = track_point(m_a, q_a, m_b, q_b, alpha)
            acceptance[b] += w * np.mean(~(inside_any(px, veto) | inside_any(py, veto)))
    return edges, acceptance


def sum_and_error(group, weight, n_groups):
    """Sum of the weights and its error over groups of events (methods 4.4):
    S_g = sum of the weights in group g; variance = G / (G - 1) * sum_g (S_g - mean S)^2."""
    per_group = np.bincount(group, weights=weight, minlength=n_groups)
    total = per_group.sum()
    variance = n_groups / (n_groups - 1) * np.sum((per_group - total / n_groups) ** 2) if n_groups > 1 else 0.0
    return total, np.sqrt(variance)


def channel_excess(m_n, event, mult, i, j, channels, ranges, rel_fwhm, multiplicity, window=100, mixes=10, seed=0, n_groups=None):
    """Per channel: corrected track excess (veto, acceptance, side bands) with its error, the
    naive band excess, node and parent end, each as (value, error); and the labels of every pair.

    Pairs of events of `multiplicity` only; control: `mixed_pairs` with `default_rng(seed)`.
    Groups: event number modulo G, G = `n_groups` (default: one group per event).
    """
    m_n = np.asarray(m_n, dtype=np.float64)
    event = np.asarray(event)
    n_events = int(event.max()) + 1
    G = n_events if n_groups is None else min(n_groups, n_events)
    keep = np.asarray(mult)[i] == multiplicity
    i, j = i[keep], j[keep]
    used, _, control = mixed_pairs(event, i, window, mixes, seed)
    first = np.concatenate([i[used]] + [a for a, _ in control])
    second = np.concatenate([j[used]] + [b for _, b in control])
    n_real = np.count_nonzero(used)
    scale = n_real / (first.size - n_real)
    weight = np.where(np.arange(first.size) < n_real, 1.0, -scale)  # real +1, control -scale
    x, y = m_n[first], m_n[second]
    ok = (x > 0) & (y > 0)
    lx, ly, weight = np.log(x[ok]), np.log(y[ok]), weight[ok]
    group = event[first[ok]] % G  # a control pair belongs to its own ion's event

    best, alpha = nearest_features(lx, ly, channels)
    F = rel_fwhm
    node = best["node"][0] <= NODE_RADIUS * F
    parent_end = (best["parent"][0] <= PARENT_RADIUS * F) & ~node
    free = ~node & ~parent_end
    band = free & (best["track"][0] <= BAND * F)
    side = free & (best["track"][0] > SIDE_BAND[0] * F) & (best["track"][0] <= SIDE_BAND[1] * F)
    veto = ranges_in_log(ranges, F, VETO)
    vetoed = inside_any(lx, veto) | inside_any(ly, veto)

    out = []
    for c, ch in enumerate(channels):
        row = {
            "naive_band": sum_and_error(group[band & (best["track"][1] == c)], weight[band & (best["track"][1] == c)], G),
            "node": sum_and_error(group[node & (best["node"][1] == c)], weight[node & (best["node"][1] == c)], G),
            "parent_end": sum_and_error(group[parent_end & (best["parent"][1] == c)], weight[parent_end & (best["parent"][1] == c)], G),
        }
        if ch.degenerate:
            row["track"] = None
            out.append(row)
            continue
        edges, acceptance = bin_edges_and_acceptance(ch, F, veto)
        mine = (best["track"][1] == c) & ~vetoed
        track_weight = np.zeros(lx.size)
        net = np.full(ALPHA_BINS, np.nan)
        for b in range(ALPHA_BINS):
            if acceptance[b] < MIN_ACCEPTANCE:
                continue
            in_bin = mine & (alpha >= edges[b]) & (alpha < edges[b + 1])
            # band minus side bands, divided by the acceptance
            w = np.where(band & in_bin, weight, 0.0) - np.where(side & in_bin, weight, 0.0)
            net[b] = w.sum() / acceptance[b]
            track_weight += w / acceptance[b]
        row["track"] = sum_and_error(group, track_weight, G)
        row["net"], row["acceptance"], row["alpha_edges"] = net, acceptance, edges
        out.append(row)
    return out


def ion_position(log_m, peak_lines, ranges, rel_fwhm):
    """Where an ion with ln(m/n) = `log_m` lies relative to the peaks (methods 5.7.4), per ion:

    - vetoed: on a peak line (within 1 F of a range);
    - near: in a node zone (within 3 F of a range);
    - direction: +1 above the nearest peak line ("up"), -1 at or below it ("down"); between two
      lines at the same distance the upper one counts as the nearest;
    - inside: between the lowest and the highest peak line (the span).

    `peak_lines`: ln(m/n) of the isotopologue lines of the ranged ions
    (`lime_apt.analysis.dissociation.peak_positions`), ascending.
    """
    vetoed = inside_any(log_m, ranges_in_log(ranges, rel_fwhm, VETO))
    near = inside_any(log_m, ranges_in_log(ranges, rel_fwhm, NODE_RADIUS))
    distance = np.abs(log_m[:, None] - peak_lines[None, ::-1])  # upper lines first: they win a tie
    nearest = peak_lines[::-1][np.argmin(distance, axis=1)]
    direction = np.where(log_m > nearest, 1, -1)
    inside = (log_m >= peak_lines[0]) & (log_m <= peak_lines[-1])
    return vetoed, near, direction, inside


def sector_excess(m_n, event, mult, i, j, ranges, peak_lines, rel_fwhm, window=100, mixes=10, seed=0, n_groups=4096):
    """The excess off the peaks by direction (methods 5.7.4) for the pairs `(i, j)`: real minus
    control pairs per mix, per region and per multiplicity of the pair's event.

    A pair is off the peaks if neither ion is on a peak line and not both are in node zones. Off
    the peaks it is, seen from the crossing of the peak lines nearest to its two ions,

    - "sector": one ion up, one down, and both inside the span of the peak lines (where the two
      fragments of a decay land: "toward" if the lighter ion is the one that is up, else "apart");
    - "outside span": one up, one down, but an ion outside the span;
    - "both up", "both down".

    The fast version walks doubles, triples and all larger events through one control each; pass
    the pairs of one of these (`pairs_within_events`, selected by multiplicity) for its numbers.
    Returns {(region, multiplicity): (value, error over groups of events, per-group sums)}.
    """
    m_n = np.asarray(m_n, dtype=np.float64)
    event = np.asarray(event)
    mult = np.asarray(mult)
    G = min(n_groups, int(event.max()) + 1)
    used, _, control = mixed_pairs(event, i, window, mixes, seed)
    first = np.concatenate([i[used]] + [a for a, _ in control])
    second = np.concatenate([j[used]] + [b for _, b in control])
    n_real = np.count_nonzero(used)
    weight = np.where(np.arange(first.size) < n_real, 1.0, -1.0 / mixes)  # real +1, control -1 per mix
    ok = (m_n[first] > 0) & (m_n[second] > 0)
    first, second, weight = first[ok], second[ok], weight[ok]
    swap = m_n[first] > m_n[second]  # lighter ion first
    lighter, heavier = np.where(swap, second, first), np.where(swap, first, second)
    vetoed_l, near_l, direction_l, inside_l = ion_position(np.log(m_n[lighter]), peak_lines, ranges, rel_fwhm)
    vetoed_h, near_h, direction_h, inside_h = ion_position(np.log(m_n[heavier]), peak_lines, ranges, rel_fwhm)
    off_peaks = ~vetoed_l & ~vetoed_h & ~(near_l & near_h)
    one_each = off_peaks & (direction_l != direction_h)
    sector = one_each & inside_l & inside_h
    regions = {
        "off peaks": off_peaks,
        "sector": sector,
        "toward": sector & (direction_l > 0),
        "apart": sector & (direction_l < 0),
        "outside span": one_each & ~sector,
        "both up": off_peaks & (direction_l > 0) & (direction_h > 0),
        "both down": off_peaks & (direction_l < 0) & (direction_h < 0),
    }
    group = event[first] % G  # a control pair belongs to its own ion's event
    pair_mult = mult[first]
    out = {}
    for name, region in regions.items():
        for m in np.unique(pair_mult):
            mine = region & (pair_mult == m)
            value, error = sum_and_error(group[mine], weight[mine], G)
            out[(name, int(m))] = (value, error, np.bincount(group[mine], weights=weight[mine], minlength=G))
    return out


def decays_from_excess(excess, acceptance, m, n_events, pool, fragments, pair_probability, kappa):
    """The number of decays D behind a sector excess E of the events of m ions (methods 5.7.4).

    A decay puts `acceptance` pairs into the sector. The control keeps every ion's own mass and
    draws its pairs from the ions of the same multiplicity, the fragments among them, so it takes
    part of that back. With phi = 2 D / (m N) the share of fragments among the ions, f the class
    shares of a fragment, s those of the other ions (pool = (1 - phi) s + phi f) and
    B(p, q) = p . `pair_probability` . q the chance that an ion from p and one from q form a
    sector pair:

        E = D * g,  g = A - 2 (1 - phi) B(f, s) - phi B(f, f) + (1 - phi) B(s, s)
                          - (1 - kappa) (m - 2) phi (B(f, f) - 2 B(f, s) + B(s, s))

    Solved by trying D on a fine grid from 0 to m N / 2 and taking the first D whose D * g reaches
    E (the smaller of the two roots); None if no D does.
    """
    best = None
    for d in np.linspace(0.0, m * n_events / 2, 20001)[1:]:
        phi = 2 * d / (m * n_events)
        s = (pool - phi * fragments) / (1 - phi)
        b_fs, b_ff, b_ss = fragments @ pair_probability @ s, fragments @ pair_probability @ fragments, s @ pair_probability @ s
        g = acceptance - 2 * (1 - phi) * b_fs - phi * b_ff + (1 - phi) * b_ss - (1 - kappa) * (m - 2) * phi * (b_ff - 2 * b_fs + b_ss)
        if d * g >= excess:
            best = d
            break
    return best
