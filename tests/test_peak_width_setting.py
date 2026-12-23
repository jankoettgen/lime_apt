"""FWHM/m once per dataset (issue #98, `app/_peak_width.py`): the value in force, notification of
every subscriber on a change and none without one, subscribers held weakly, and a deleted widget
dropped instead of called."""

from types import SimpleNamespace


def test_value_is_the_entered_one_else_the_estimate():
    from lime_apt.app._peak_width import PeakWidthSetting

    setting = PeakWidthSetting()
    assert setting.value() is None
    estimate = SimpleNamespace(value=3e-3)
    setting.set_estimate(estimate)
    assert setting.value() == 3e-3
    setting.set_manual(4e-3)
    assert setting.value() == 4e-3 and setting.estimate is estimate
    setting.set_manual(None)
    assert setting.value() == 3e-3


def test_subscribers_are_told_of_every_change_and_only_of_changes():
    from PySide6.QtCore import QObject

    from lime_apt.app._peak_width import PeakWidthSetting

    class Listener(QObject):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def changed(self):
            self.calls += 1

    setting = PeakWidthSetting()
    a, b = Listener(), Listener()
    setting.subscribe(a.changed)
    setting.subscribe(a.changed)  # once only
    setting.subscribe(b.changed)
    setting.set_manual(4e-3)
    assert (a.calls, b.calls) == (1, 1)
    setting.set_manual(4e-3)  # no change
    estimate = SimpleNamespace(value=3e-3)
    setting.set_estimate(estimate)
    setting.set_estimate(estimate)  # the same one
    setting.set_estimate(None)  # no estimate is never one
    assert (a.calls, b.calls) == (2, 2)
    setting.unsubscribe(a.changed)
    setting.set_manual(None)
    assert (a.calls, b.calls) == (2, 3)


def test_a_subscriber_is_held_weakly_and_a_deleted_one_is_not_called():
    import gc

    import shiboken6
    from PySide6.QtCore import QObject

    from lime_apt.app._peak_width import PeakWidthSetting

    calls = []

    class Listener(QObject):
        def changed(self):
            calls.append(self)

    setting = PeakWidthSetting()
    dropped, deleted = Listener(), Listener()
    setting.subscribe(dropped.changed)
    setting.subscribe(deleted.changed)
    del dropped
    gc.collect()
    shiboken6.delete(deleted)  # the Qt object gone, the Python wrapper still referenced here
    setting.set_manual(4e-3)
    assert calls == []
    assert setting._subscribers == []
