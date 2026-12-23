"""The relative peak width FWHM/m of one dataset, shared by the views that use it (issue #98).

The tile "PME without in-flight dissociation" of the multiplicity view and the section "Decay
channels" of the Saxey view both work in units of F = FWHM/m. It exists once per dataset
(`Dataset.peak_width`): either entered (`manual`) or estimated from the dataset (`manual` None, the
value of `estimate`, `lime_apt.analysis.dissociation.estimate_relative_peak_width`, once a worker
has made it). Both views show and change this one value; a change at either place notifies every
view subscribed to it at once, so the other shows it too. It is not remembered: a new dataset, or
the same file loaded again, starts estimated.

No analysis here (see "Code conventions" in CONTRIBUTING.md): this only holds the setting and the estimate
a worker computed.

Subscribers are held weakly (`weakref.WeakMethod`): a dataset outlives a view that was closed
before it (tests reuse one dataset for several views), and a strong reference would keep the
view's Python wrapper, and everything it holds, alive for as long as the dataset. A subscriber
whose Qt object is already deleted is dropped, not called.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable

import shiboken6


class PeakWidthSetting:
    """FWHM/m of one dataset: `manual` (entered, or None for the estimate) and `estimate`."""

    def __init__(self) -> None:
        self.manual: float | None = None
        self.estimate = None  # PeakWidthEstimate or None
        self._subscribers: list[weakref.WeakMethod] = []

    def value(self) -> float | None:
        """The F in force: the entered one, else the estimate's (None if neither is there)."""
        if self.manual is not None:
            return self.manual
        return self.estimate.value if self.estimate is not None else None

    def set_manual(self, rel_fwhm: float | None) -> None:
        """Enter F (None: back to the estimate); notifies the subscribers if it changed."""
        rel_fwhm = None if rel_fwhm is None else float(rel_fwhm)
        if rel_fwhm == self.manual:
            return
        self.manual = rel_fwhm
        self._notify()

    def set_estimate(self, estimate) -> None:
        """Keep the estimate a worker made; notifies the subscribers if it is a new one."""
        if estimate is None or estimate is self.estimate:
            return
        self.estimate = estimate
        self._notify()

    def subscribe(self, method: Callable[[], None]) -> None:
        """Call `method` (a bound method of a QObject) after every change."""
        if not any(ref() == method for ref in self._subscribers):
            self._subscribers.append(weakref.WeakMethod(method))

    def unsubscribe(self, method: Callable[[], None]) -> None:
        self._subscribers = [ref for ref in self._subscribers if ref() is not None and ref() != method]

    def _notify(self) -> None:
        alive = []
        for ref in self._subscribers:
            method = ref()
            if method is None or not shiboken6.isValid(method.__self__):
                continue
            alive.append(ref)
        self._subscribers = alive
        for ref in alive:
            method = ref()
            if method is not None and shiboken6.isValid(method.__self__):
                method()
