"""Reference: the dead-time histogram.

Tab "Dead-time histogram". Fast version: `lime_apt.analysis.detector.dead_time_histogram`.
Method: docs/user_guide.md#dead-time-evidence.

Two ions that arrive close together in space and in time are not both registered. The pairs
that are missing show as an empty corner at small distance and small time-of-flight difference.
"""

import numpy as np


def dead_time_histogram(det_x, det_y, tof, i, j, distance_bins, tof_bins, mult=None, multiplicity_range=None):
    """Counts of the pairs `(i, j)` over detector distance (mm) and time-of-flight difference (ns).

    distance = sqrt((x_i - x_j)**2 + (y_i - y_j)**2)
    delta t  = tof_j - tof_i      signed: j is the later ion of the event, so mostly positive

    `multiplicity_range = (lowest, highest)` keeps the pairs of events with that many ions;
    `mult` (ions in the event of every ion) is needed for it.
    """
    if multiplicity_range is not None:
        lowest, highest = multiplicity_range
        keep = (mult[i] >= lowest) & (mult[i] <= highest)
        i, j = i[keep], j[keep]
    distance = np.hypot(det_x[i] - det_x[j], det_y[i] - det_y[j])
    delta_t = tof[j] - tof[i]
    counts, distance_edges, tof_edges = np.histogram2d(distance, delta_t, bins=[distance_bins, tof_bins])
    return {"distance_edges": distance_edges, "tof_edges": tof_edges, "counts": counts}
