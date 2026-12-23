"""Reference: pulse gaps between events and the mean detection rate.

Tab "Pulse statistics". Fast version: `lime_apt.analysis.spectrum.pulse_statistics`.
Method: docs/user_guide.md#pulse-statistics-pslep (the pslep convention).
"""

import numpy as np


def pulse_statistics(pslep, event):
    """The pulse gap of every event, and ions per pulse over the whole measurement.

    `pslep` ("pulses since last event pulse") is written on the first ion of an event only: the
    number of pulses since the event before, pulses without any ion included. The later ions of
    the event carry 0, which is not a gap. So: one value per event, from its first ion.

        total pulses        = sum of the gaps
        mean ions per pulse = ions / total pulses
    """
    pslep = np.asarray(pslep)
    event = np.asarray(event)
    is_first_ion = np.r_[True, event[1:] != event[:-1]]
    pulse_gaps = pslep[is_first_ion]
    total_pulses = int(pulse_gaps.sum())
    return {
        "pulse_gaps": pulse_gaps,
        "n_events": pulse_gaps.size,
        "n_ions": pslep.size,
        "total_pulses": total_pulses,
        "mean_ions_per_pulse": pslep.size / total_pulses if total_pulses > 0 else float("nan"),
    }
