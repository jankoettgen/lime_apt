"""Reference: are large bursts written as two events in consecutive pulses?

Section "Events split across pulses" of the tab "Multiplicity statistics".
Fast version: `lime_apt.analysis.split_events.split_event_diagnosis`.

If the acquisition writes one large burst as two events, the second starts where the first ends:
all its hits are later than the last hit of the first, and it begins shortly after it. Two events
of two different pulses have no such order. So for every pair of events in consecutive pulses

    difference = first hit of the following event - last hit of the event before      (ns)

is compared with two controls: the same events before with the following event of another pair
(shuffled), and pairs of events 2 to 10 pulses apart. Method: docs/user_guide.md#multiplicity-split-events.
"""

import numpy as np

LATER_PULSES = (2, 10)
LATE_QUANTILE = 0.90
QUANTILE_SAMPLE = 2_000_000


def ratio_over_blocks(numerator, denominator):
    """sum(numerator) / sum(denominator) over the blocks with a denominator, and its standard error:
    Var = n / (n - 1) * sum((numerator - ratio * denominator)**2) / sum(denominator)**2."""
    used = denominator > 0
    if not used.any():
        return np.nan, np.nan
    ratio = numerator[used].sum() / denominator[used].sum()
    n = used.sum()
    if n < 2:
        return ratio, np.nan
    variance = n / (n - 1) * np.sum((numerator[used] - ratio * denominator[used]) ** 2) / denominator[used].sum() ** 2
    return ratio, np.sqrt(variance)


def split_event_diagnosis(
    tof, event, pslep, classes, window_ns=50.0, mixes=5, seed=0, n_blocks=20, histogram_range_ns=(-500.0, 500.0), bin_width_ns=10.0
):
    """Per class `(lowest, highest)` of the multiplicity of the event before (highest None = open):
    how often the next pulse has an event, and for those pairs the difference above against the
    controls. Returns a dict with one entry per class under each name, as the fast version.
    """
    n_events = int(event.max()) + 1
    first_ion = np.flatnonzero(np.r_[True, event[1:] != event[:-1]])
    size = np.diff(np.r_[first_ion, event.size])
    ions_of = [slice(start, start + n) for start, n in zip(first_ion, size)]  # the ions of each event
    first_hit = np.array([tof[ions].min() for ions in ions_of], dtype=float)
    last_hit = np.array([tof[ions].max() for ions in ions_of], dtype=float)
    gap = pslep[first_ion]  # pulses since the event before; 1 = the directly following pulse
    block = np.minimum(np.arange(n_events) * n_blocks // n_events, n_blocks - 1)
    edges = histogram_range_ns[0] + bin_width_ns * np.arange(round((histogram_range_ns[1] - histogram_range_ns[0]) / bin_width_ns) + 1)

    # The pairs in consecutive pulses, named by their second event, in file order. Each mix draws
    # one random number per such pair; within a class and block the pairs are put in the order of
    # these numbers, and each gets the following event of the next pair in that order (the last
    # one that of the first).
    direct = [e for e in range(1, n_events) if gap[e] == 1]
    keys = [np.random.default_rng([seed, mix]).random(len(direct)) for mix in range(mixes)]

    names = (
        "n_predecessors", "next_pulse_fraction", "next_pulse_fraction_err", "n_pairs", "n_pairs_shuffled", "n_pairs_later",
        "histogram", "histogram_shuffled", "histogram_later", "entirely_later", "entirely_later_err",
        "entirely_later_shuffled", "entirely_later_later", "within", "within_err", "within_shuffled", "within_later",
        "before", "before_shuffled", "excess", "excess_err",
    )  # fmt: skip
    out = {name: [] for name in names}
    for lowest, highest in classes:

        def in_class(e):
            return size[e - 1] >= lowest and (highest is None or size[e - 1] <= highest)  # noqa: B023

        followers = [e for e in range(1, n_events) if in_class(e)]  # events whose predecessor is in the class
        pairs = [e for e in followers if gap[e] == 1]
        later = [e for e in followers if LATER_PULSES[0] <= gap[e] <= LATER_PULSES[1]]
        difference = np.array([first_hit[e] - last_hit[e - 1] for e in pairs])
        difference_later = np.array([first_hit[e] - last_hit[e - 1] for e in later])

        per_block = {name: np.zeros(n_blocks) for name in ("predecessors", "next_pulse", "pairs", "later", "within", "shuffled_pairs", "shuffled_within", "shuffled_later")}
        for e in followers:
            per_block["predecessors"][block[e]] += 1
            per_block["next_pulse"][block[e]] += gap[e] == 1
        for e, d in zip(pairs, difference):
            per_block["pairs"][block[e]] += 1
            per_block["later"][block[e]] += d > 0
            per_block["within"][block[e]] += 0 <= d < window_ns

        shuffled = []  # (difference, block) of every control pair, all mixes together
        for mix in range(mixes):
            key_of = dict(zip(direct, keys[mix]))
            for b in range(n_blocks):
                members = sorted((e for e in pairs if block[e] == b), key=lambda e: key_of[e])
                if len(members) < 2:
                    continue  # a pair alone in its block has no partner
                for position, e in enumerate(members):
                    partner = members[(position + 1) % len(members)]
                    shuffled.append((first_hit[partner] - last_hit[e - 1], b))
        for d, b in shuffled:
            per_block["shuffled_pairs"][b] += 1
            per_block["shuffled_later"][b] += d > 0
            per_block["shuffled_within"][b] += 0 <= d < window_ns
        difference_shuffled = np.array([d for d, _ in shuffled])

        out["n_predecessors"].append(len(followers))
        fraction, error = ratio_over_blocks(per_block["next_pulse"], per_block["predecessors"])
        out["next_pulse_fraction"].append(fraction)
        out["next_pulse_fraction_err"].append(error)
        out["n_pairs"].append(len(pairs))
        out["n_pairs_shuffled"].append(round(len(shuffled) / mixes))
        out["n_pairs_later"].append(len(later))
        out["histogram"].append(np.histogram(difference, edges)[0] if len(pairs) else np.zeros(edges.size - 1))
        out["histogram_shuffled"].append(np.histogram(difference_shuffled, edges)[0] / mixes if len(shuffled) else np.zeros(edges.size - 1))
        out["histogram_later"].append(np.histogram(difference_later, edges)[0] if len(later) else np.zeros(edges.size - 1))
        for name, counted in (("entirely_later", "later"), ("within", "within")):
            fraction, error = ratio_over_blocks(per_block[counted], per_block["pairs"])
            out[name].append(fraction)
            out[name + "_err"].append(error)
            out[name + "_shuffled"].append(ratio_over_blocks(per_block["shuffled_" + counted], per_block["shuffled_pairs"])[0])
        out["entirely_later_later"].append(np.mean(difference_later > 0) if len(later) else np.nan)
        out["within_later"].append(np.mean((difference_later >= 0) & (difference_later < window_ns)) if len(later) else np.nan)
        out["before"].append(np.mean((difference >= -window_ns) & (difference < 0)) if len(pairs) else np.nan)
        out["before_shuffled"].append(np.mean((difference_shuffled >= -window_ns) & (difference_shuffled < 0)) if len(shuffled) else np.nan)
        # Excess: per block, pairs within the window minus the control's mean number there; over
        # the blocks that have a control. A lower bound on the share of split bursts.
        has_control = per_block["shuffled_pairs"] > 0
        excess, error = ratio_over_blocks(
            np.where(has_control, per_block["within"] - per_block["shuffled_within"] / mixes, 0.0),
            np.where(has_control, per_block["pairs"], 0.0),
        )
        out["excess"].append(excess)
        out["excess_err"].append(error)
    result = {name: np.array(values) for name, values in out.items()}
    result["bin_edges"] = edges

    # Late ions per multiplicity: share of ions later than the 90 % quantile of all ions (taken on
    # every k-th ion, as the fast version does), with the error over events (methods 4.5).
    threshold = np.quantile(tof[:: max(1, tof.size // QUANTILE_SAMPLE)], LATE_QUANTILE)
    late = np.array([np.sum(tof[ions] > threshold) for ions in ions_of], dtype=float)
    result["late_threshold_ns"] = threshold
    result["multiplicities"] = np.unique(size)
    fractions, errors = [], []
    for m in result["multiplicities"]:
        z = late[size == m]
        n = z.size
        p = z.sum() / (m * n)
        fractions.append(p)
        errors.append(np.sqrt(n / (n - 1) * np.sum((z - p * m) ** 2)) / (m * n) if n > 1 else np.nan)
    result["late_fraction"] = np.array(fractions)
    result["late_fraction_err"] = np.array(errors)
    return result
