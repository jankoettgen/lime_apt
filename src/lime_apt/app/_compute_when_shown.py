"""Compute a view's result when the view is shown, not when its dataset is loaded (issue #51).

Loading a dataset builds every view of it at once. When each started its computation right away,
loading a dataset of 65 million ions kept nine workers busy at the same time, for two and a half
minutes, and peaked at 15 GiB, for tabs nobody had opened yet. A view with this mixin computes
only while it is shown: the tab visible when the dataset is loaded computes at once, any other at
its first showing. A setting that changes while the tab is hidden -- the species selection in the
species list, another range file -- waits for the next showing too, and then gives one
computation for the state in force by then. Once computed, nothing is recomputed on showing.

The view calls `self._shown_or_deferred("_method")` at the point where a computation would start:
it returns True when the view is shown (go on), and otherwise notes the method -- by name, so no
reference cycle through a bound method keeps the view alive -- and returns False (stop there).
`showEvent` calls the noted methods, each once, in the order they were first noted. Put the mixin
before `QWidget` in the bases.

The succession view introduced this behavior on its own (issue #50); it uses this mixin now, like
every view whose computation on a large dataset takes seconds or gigabytes.

`HoldComputationsMixin` (a base of `ComputeWhenShownMixin`, used on its own by the views without
it) holds computations back while several settings change at once ("Reset to defaults",
`_view_settings`): inside `holding_computations()` a computation is noted instead of started, each
once, and started when the block ends -- so a reset of ten settings computes once, not ten times,
while every setting's own signal still updates what depends on it (enabled fields, texts).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager


class HoldComputationsMixin:
    """See the module docstring. A view that does not defer through `_shown_or_deferred` calls
    `_held("_method")` where its computation would start, and stops there if it returns True."""

    def _held(self, method_name: str) -> bool:
        """True (and `method_name` noted) inside `holding_computations()`; else False."""
        held = self.__dict__.get("_held_computations")
        if held is None:
            return False
        if method_name not in held:
            held.append(method_name)
        return True

    @contextmanager
    def holding_computations(self) -> Iterator[None]:
        """Note the computations requested inside, and start each once at the end (in the order
        first requested). Nothing is started if the block raises."""
        if "_held_computations" in self.__dict__:  # nested: the outer block starts them
            yield
            return
        self.__dict__["_held_computations"] = []
        try:
            yield
        except BaseException:
            self.__dict__.pop("_held_computations", None)
            raise
        for name in self.__dict__.pop("_held_computations"):
            getattr(self, name)()


class ComputeWhenShownMixin(HoldComputationsMixin):
    """See the module docstring."""

    def _shown_or_deferred(self, method_name: str) -> bool:
        """True if the view is shown (compute now); else note `method_name` for the next showing.
        While its show event is handled the view counts as shown (also for a show event sent by
        hand, as tests do, after which `isVisible()` stays false). Inside `holding_computations()`
        it is noted for the end of that block instead."""
        if self._held(method_name):
            return False
        if self.isVisible() or self.__dict__.get("_handling_show_event"):
            return True
        pending = self.__dict__.setdefault("_deferred_computations", [])
        if method_name not in pending:
            pending.append(method_name)
        return False

    def _has_deferred_computation(self) -> bool:
        """Whether a computation waits for the next showing."""
        return bool(self.__dict__.get("_deferred_computations"))

    def _forget_deferred_computations(self) -> None:
        """Drop what waits for the next showing (e.g. a view that has nothing to compute any more)."""
        self.__dict__.pop("_deferred_computations", None)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        pending = self.__dict__.pop("_deferred_computations", None)
        self.__dict__["_handling_show_event"] = True
        try:
            for name in pending or ():
                getattr(self, name)()
        finally:
            self.__dict__.pop("_handling_show_event", None)
