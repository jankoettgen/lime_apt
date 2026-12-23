"""Issue #104: the squared plot of the Saxey view measures its chrome only on a layout that shows the
widget's current size, never squeezes itself on a stale one, and stops checking once it is square.

What went wrong: `SquarePlotWidget.resizeEvent` set the new width right away while the plot had no
width limit. That is a resize nested in the resize event, after which the viewport -- and with it the
PlotItem and the ViewBox -- kept the old size until something else resized the widget. The check after
the layout pass then measured a chrome too wide by the size change (584 px instead of 147 at 300 %),
took it for the plot's (it had not settled before), capped the height at the 50 px floor, and the ViewBox
was left 441 x 4 px; with no settled chrome to fall back on, the check re-queued itself every few
milliseconds for good (logs of a measurement script outside the repository)."""

import time

from gui_helpers import show_at
from test_app import _close_widget, _showing
from test_saxey_channel_table import _app, _dataset
from test_saxey_decay_channels import _wait_saxey
from test_saxey_decay_layout import _settle

SQUARE_TOLERANCE = 12  # as test_saxey_decay_layout


def _record_checks(monkeypatch):
    """Patch the squaring check (before a view is built: its timer connects the bound method) to record,
    per check of a plot, (widget size, viewport size, PlotItem size)."""
    from lime_apt.app._plot_common import SquarePlotWidget

    seen = []
    original = SquarePlotWidget._square_after_layout

    def recording(self):
        item = self.getPlotItem().geometry()
        seen.append((self, self.contentsRect().size().toTuple(), self.viewport().size().toTuple(),
                     (round(item.width()), round(item.height()))))  # fmt: skip
        original(self)

    monkeypatch.setattr(SquarePlotWidget, "_square_after_layout", recording)
    return seen


def _quiet_for(app, view, seen, seconds=0.4):
    """No squaring check of the plot and no change of its size for `seconds`."""
    before, size = len([s for s in seen if s[0] is view._plot]), view._plot.size()
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)
    after = len([s for s in seen if s[0] is view._plot])
    return after == before and view._plot.size() == size and not view._plot._square_timer.isActive()


def test_every_check_measures_a_layout_that_shows_the_widgets_size_and_the_plot_comes_to_rest(tmp_path, monkeypatch):
    app = _app()
    seen = _record_checks(monkeypatch)
    from lime_apt.app.saxey_view import SaxeyView

    view = _showing(SaxeyView())
    try:
        view._view_settings.reset()
        view._mass_hi_spin.setValue(200.0)
        show_at(view, 1000, 650)
        view.set_dataset(_dataset(tmp_path, 0))
        _wait_saxey(app, view)
        _settle(app)
        sizes = [(1400, 950), (1000, 600), (1300, 900), (1100, 1000), ("open", None), (1450, 950), (1000, 640), (1250, 980)]
        for w, h in sizes:
            if w == "open":
                view._decay_panel.set_expanded(True)
            else:
                view.resize(w, h)
            _settle(app)
            stale = [(c, v, i) for p, c, v, i in seen if p is view._plot and not (c == v and v == i)]
            assert not stale, f"after {w}x{h}: checks measured a layout of another size (widget, viewport, PlotItem): {stale[:3]}"
            box = view._plot.getViewBox().geometry()
            assert box.width() >= 100 and box.height() >= 100, (w, h, box)  # not squeezed
            assert abs(box.width() - box.height()) <= SQUARE_TOLERANCE, (w, h, box)
            assert view._plot.width() <= view._splitter.widget(0).width() + 1  # fits its area
            assert _quiet_for(app, view, seen), f"after {w}x{h} the plot is still being checked or resized"
    finally:
        _close_widget(view)


def test_a_squeezed_plot_without_a_settled_chrome_lifts_its_cap_instead_of_checking_on_and_on(tmp_path):
    """The way out of the squeezed state, whatever led into it: a plot capped so low that its ViewBox
    has no room, before it ever settled. It used to re-check every few milliseconds and stay 441 x 4."""
    from lime_apt.app._plot_common import MIN_SQUARE_WIDTH
    from lime_apt.app.saxey_view import SaxeyView

    app = _app()
    view = _showing(SaxeyView())
    try:
        view._view_settings.reset()
        view._mass_hi_spin.setValue(200.0)
        show_at(view, 1300, 900)
        view.set_dataset(_dataset(tmp_path, 0))
        _wait_saxey(app, view)
        _settle(app)
        plot = view._plot
        view._decay_panel.set_expanded(True)
        _settle(app)
        # the state the stale measure left: no settled chrome, the height capped at the floor
        for name in ("_good_chrome", "_widest_chrome"):
            plot.__dict__.pop(name, None)
        plot.setMaximumHeight(MIN_SQUARE_WIDTH)
        plot._square_timer.start()
        calls = []
        plot._square_timer.timeout.connect(_Counter(calls).hit)
        _settle(app, 200)
        box = plot.getViewBox().geometry()
        assert box.height() >= 100 and abs(box.width() - box.height()) <= SQUARE_TOLERANCE, box
        assert len(calls) < 30, f"{len(calls)} checks in about a second"
        assert not plot._square_timer.isActive()
    finally:
        _close_widget(view)


class _Counter:
    """A plain recorder for a signal (a bound method: no lambda capturing a widget)."""

    def __init__(self, calls: list) -> None:
        self.calls = calls

    def hit(self) -> None:
        self.calls.append(time.monotonic())
