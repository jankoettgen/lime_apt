"""The tile "PME without in-flight dissociation" of the multiplicity view (issues #26 part 4, #95, #98):
off by default and then nothing changes. Its large number is the PME without the decays of the
assigned decay channels (± marked statistical); below it "without the assigned decay channels", with
the efficiency correction the corrected value, the value with the whole sector excess taken out
("upper estimate") and a hint line that depends on the data. The tile counts "Decay channels" itself
when they are not counted at its FWHM/m (in the background, cancellable), with the Saxey view's
computation and result cache, and shares the result with it either way round. Without a decay
channel in the ranges the large number is the observed PME. The tooltip has, under "Further values",
the model-dependent line on events of four or more ions with the multiplicities left out and the
share of the excess that is "both heavier"; then the explanations with the systematics of the sector
value. No text calls a value a bound, a limit, "at least" or "at most". Grayed in the ranged
variants, remembered, and with the numbers of the analysis."""

import time

import numpy as np
import pytest
import synthetic_dissociation as sd
from test_app import _close_widget, _showing
from test_saxey_decay_channels import _wait_decay, _wait_saxey, _write_epos

from lime_apt.analysis.dissociation import (
    off_peak_excess,
    pme_without_dissociation,
    random_track_acceptance,
)

F = 4e-3
FORBIDDEN = ("bound", "limit", "at least", "at most")


def _dataset(tmp_path, seed=0, rare=False, decays=1500, with_parent=True, **kwargs):
    """Events of 1 to 4 ions with decays among the doubles; with `rare` also a few events of 7
    ions, too few to find a partner of their multiplicity in the control."""
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    sizes, shares = ((1, 2, 3, 4, 7), (0.5, 0.3, 0.15, 0.0497, 0.0003)) if rare else ((1, 2, 3, 4), (0.5, 0.3, 0.15, 0.05))
    m_n, mult, event = sd.dataset(40_000, decays=decays, seed=seed, rel_fwhm=F, multiplicities=sizes, probabilities=shares, **kwargs)
    path = tmp_path / f"tile_{seed}_{decays}.epos"
    _write_epos(path, m_n, mult, event)
    return Dataset(name=path.name, epos=read_epos(path), ranges=sd.ranges(F, with_parent=with_parent))


def _wait(app, view, attribute, done, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        worker = getattr(view, attribute)
        if worker is not None and not worker.isRunning() and done():
            app.processEvents()
            return
        time.sleep(0.02)
    raise AssertionError(f"{attribute} did not finish")


def _start(app, view, dataset, width=F):
    view.set_dataset(dataset)
    _wait(app, view, "_worker", lambda: view._last_result is not None)
    if width is not None:
        view.set_dissociation_width(width)
    view._dissociation_checkbox.setChecked(True)
    _wait(app, view, "_dissociation_worker", lambda: view._dissociation_shown is not None, timeout=600.0)


def _assert_wording(tile):
    """None of the tile's texts calls a value a bound, a limit, "at least" or "at most"."""
    for text in (tile.caption_label.text(), tile.value_label.text(), tile.detail_label.text(), tile.toolTip()):
        lowered = " ".join(text.lower().split())
        for word in FORBIDDEN:
            assert word not in lowered, (word, text)


def _decay_key(dataset, width=F):
    from lime_apt.analysis.decay_tracks import decay_channels
    from lime_apt.app.decay_channels_panel import decay_result_key

    return decay_result_key(dataset, width, decay_channels(dataset.effective_ranges).channels)


def test_tile_is_off_by_default_and_then_nothing_changes(tmp_path):
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.multiplicity_view import MultiplicityView

    app = QApplication.instance() or QApplication([])
    view = _showing(MultiplicityView())
    try:
        view.set_dataset(_dataset(tmp_path))
        _wait(app, view, "_worker", lambda: view._last_result is not None)
        assert not view._dissociation_checkbox.isChecked()
        assert not view._dissociation_tile.isVisible()
        assert view._dissociation_worker is None
        assert view.plot_parameters()["Estimate PME without in-flight dissociation"] is False
    finally:
        _close_widget(view)


def test_large_number_is_the_pme_without_the_assigned_channels_counted_by_the_tile(tmp_path):
    """Follow-up study, decision 1 and 3: the large number is PME' with only the assigned channels'
    decays taken out, and it does not wait for a click in the Saxey view: with "Decay channels" not
    counted at this FWHM/m the tile counts them itself, with the section's own computation, stores
    the result under the section's key and announces it. Below: "without the assigned decay
    channels", the sector value as "whole sector excess taken out (upper estimate)" and the hint."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.decay_tracks import decay_channels
    from lime_apt.analysis.dissociation import (
        assigned_channels,
        pme_without_assigned_channels,
    )
    from lime_apt.app._value_tile_common import format_value_with_error
    from lime_apt.app.decay_channels_panel import count_decay_channels
    from lime_apt.app.multiplicity_view import HINT_CORRELATED, MultiplicityView

    app = QApplication.instance() or QApplication([])
    dataset = _dataset(tmp_path, seed=4)
    epos = dataset.epos
    view = _showing(MultiplicityView())
    announced = []
    view.decay_result_ready.connect(lambda: announced.append(True))
    try:
        _start(app, view, dataset)
        assert view._dissociation_worker._count is not None  # counted by the tile
        counted = dataset.results.get(_decay_key(dataset))
        assert counted is not None and counted.rel_fwhm == F and announced
        # the same as the section's own count
        fresh = count_decay_channels(dataset, None, decay_channels(dataset.effective_ranges).channels, F)
        numbers = assigned_channels(fresh)
        assert numbers == (1,)
        expected = pme_without_assigned_channels(epos.mult, epos.event, fresh, numbers)
        assert expected.removed[2] > 1000
        _key, _excess, _acceptance, (main, _every, _uncorrected, _observed) = view._dissociation_shown
        tile = view._dissociation_tile
        assert view._assigned_shown == (numbers, expected)
        assert tile.value_label.text() == format_value_with_error(expected.pme * 100, expected.pme_err * 100, "%") + " stat."
        assert tile.detail_label.text().split("\n") == [
            "without the assigned decay channels",
            f"whole sector excess taken out (upper estimate): {main.pme * 100:.2f} %",
            HINT_CORRELATED,
        ]
        assert main.pme < expected.pme  # the whole sector takes out more
        _assert_wording(tile)
        params = view.plot_parameters()
        assert params["dissociation: PME without the assigned decay channels"] == expected.pme
        assert params["dissociation: PME without the assigned decay channels error"] == expected.pme_err
        assert params["dissociation: PME whole sector excess taken out (upper estimate)"] == main.pme
        assert params["dissociation: assigned channels"] == "1"
        assert params["dissociation: hint"] == HINT_CORRELATED

        # with the efficiency correction: the corrected large number, and the sector's corrected value
        view._correction_checkbox.setChecked(True)
        _wait(app, view, "_dissociation_worker", lambda: view._assigned_shown[1].corrected is not None
              and view._dissociation_shown[3][0].corrected is not None)  # fmt: skip
        assert view._dissociation_worker._count is None  # nothing counted again
        big = view._assigned_shown[1]
        main = view._dissociation_shown[3][0]
        assert tile.detail_label.text().split("\n") == [
            "without the assigned decay channels",
            f"corrected for ε = {big.efficiency:.2f}: " + format_value_with_error(big.corrected * 100, big.corrected_err * 100, "%"),
            f"whole sector excess taken out (upper estimate): {main.pme * 100:.2f} %, corrected {main.corrected * 100:.2f} %",
            HINT_CORRELATED,
        ]
        _assert_wording(tile)
    finally:
        view._view_settings.reset()
        _close_widget(view)


def test_tile_and_decay_channels_share_the_count_in_either_order(tmp_path):
    """Counted by the tile first, the open section "Decay channels" shows that result without
    counting (the main window passes the tile's `decay_result_ready` to `refresh_decay_from_cache`);
    counted in the Saxey view first, the tile takes it from the cache without counting."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.dissociation import (
        assigned_channels,
        pme_without_assigned_channels,
    )
    from lime_apt.app.multiplicity_view import MultiplicityView
    from lime_apt.app.saxey_view import SaxeyView

    app = QApplication.instance() or QApplication([])
    view = saxey = None
    try:
        # the tile first, the section open and waiting for "Compute"
        dataset = _dataset(tmp_path, seed=5)
        view = _showing(MultiplicityView())
        saxey = _showing(SaxeyView())
        saxey.decay_result_ready.connect(view.refresh_assigned_channels)  # as the main window does
        view.decay_result_ready.connect(saxey.refresh_decay_from_cache)  # as the main window does
        saxey._mass_hi_spin.setValue(200.0)
        saxey.set_dataset(dataset)
        _wait_saxey(app, saxey)
        saxey._decay_panel.set_manual_width(F)
        saxey._decay_panel.set_expanded(True)
        assert saxey._decay_panel.result() is None
        _start(app, view, dataset)
        counted = dataset.results.get(_decay_key(dataset))
        assert counted is not None
        app.processEvents()
        assert saxey._decay_worker is None  # nothing counted there
        assert saxey._decay_panel.result() is counted
        _close_widget(view)
        _close_widget(saxey)
        view = saxey = None

        # the Saxey view first
        (tmp_path / "second").mkdir()
        dataset = _dataset(tmp_path / "second", seed=6)
        view = _showing(MultiplicityView())
        saxey = _showing(SaxeyView())
        saxey.decay_result_ready.connect(view.refresh_assigned_channels)
        view.decay_result_ready.connect(saxey.refresh_decay_from_cache)
        saxey._mass_hi_spin.setValue(200.0)
        saxey.set_dataset(dataset)
        _wait_saxey(app, saxey)
        saxey._decay_panel.set_manual_width(F)
        saxey._decay_panel.set_expanded(True)
        saxey._decay_panel._compute_button.click()
        _wait_decay(app, saxey)
        result = saxey._decay_panel.result()
        _start(app, view, dataset)
        assert view._dissociation_worker._count is None  # taken from the cache
        epos = dataset.epos
        assert view._assigned_shown[1] == pme_without_assigned_channels(epos.mult, epos.event, result, assigned_channels(result))
    finally:
        for widget in (view, saxey):
            if widget is not None:
                widget._view_settings.reset()
                _close_widget(widget)


def test_the_tiles_computation_can_be_cancelled_and_started_again(tmp_path):
    """The tile's computation (the sector and the count of the decay channels) runs in the
    background and can be cancelled with the button beside the tile's controls; it then stays
    cancelled until "Compute" starts it again."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.multiplicity_view import MultiplicityView

    app = QApplication.instance() or QApplication([])
    dataset = _dataset(tmp_path, seed=8)
    view = _showing(MultiplicityView())
    try:
        view.set_dataset(dataset)
        _wait(app, view, "_worker", lambda: view._last_result is not None)
        view.set_dissociation_width(F)
        button = view._dissociation_cancel_button
        assert button.isHidden()
        view._dissociation_checkbox.setChecked(True)
        assert not button.isHidden() and button.text() == "Cancel" and button.isEnabled()
        assert view._dissociation_tile.value_label.text() == "…"
        worker = view._dissociation_worker
        button.click()
        _wait(app, view, "_dissociation_worker", lambda: True)
        tile = view._dissociation_tile
        assert view._dissociation_shown is None
        assert tile.value_label.text() == "–" and "cancelled" in tile.detail_label.text()
        assert button.text() == "Compute" and not button.isHidden()
        view._recompute_dissociation()  # stays cancelled
        assert view._dissociation_worker is worker
        assert dataset.results.get(_decay_key(dataset)) is None
        button.click()
        assert view._dissociation_worker is not worker
        _wait(app, view, "_dissociation_worker", lambda: view._dissociation_shown is not None)
        assert button.isHidden()
        assert tile.detail_label.text().startswith("without the assigned decay channels")
    finally:
        view._view_settings.reset()
        _close_widget(view)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"decays": 1500}, "correlated"),  # sector significant, "both heavier" a small share
        ({"decays": 800, "correlated_tails": 3000}, "delays"),  # significant, "both heavier" large
        ({"decays": 0, "correlated_tails": 3000}, None),  # the sector does not move the PME
    ],
    ids=["decays", "decays-and-delays", "not-significant"],
)
def test_hint_line_follows_the_data(tmp_path, kwargs, expected):
    """Decision 4 (criterion as decided on 2026-11-12: the sector's effect on the PME): if taking out
    the whole sector excess moves the PME by more than 3 times its statistical error, and "both
    heavier" is more than a third of the doubles' excess off the peaks, the hint is "sector excess
    largely shared delays, not decays"; significant with a smaller share "sector may include
    correlated pairs that are not decays"; not significant: no hint line."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.multiplicity_view import (
        HINT_CORRELATED,
        HINT_DELAYS,
        MultiplicityView,
    )

    app = QApplication.instance() or QApplication([])
    view = _showing(MultiplicityView())
    try:
        _start(app, view, _dataset(tmp_path, seed=7, **kwargs))
        _key, excess, _acceptance, (main, _every, _uncorrected, observed) = view._dissociation_shown
        shift = (observed.pme - main.pme) / main.pme_err
        share = excess.share("both up", 0)
        lines = view._dissociation_tile.detail_label.text().split("\n")
        assert lines[1].startswith("whole sector excess taken out (upper estimate): ")
        if expected is None:
            assert shift <= 3, shift
            assert len(lines) == 2
            assert view.plot_parameters()["dissociation: hint"] == ""
        else:
            assert shift > 3, shift
            assert (share > 1 / 3) is (expected == "delays"), share
            assert lines[2] == (HINT_DELAYS if expected == "delays" else HINT_CORRELATED)
        assert HINT_DELAYS == "sector excess largely shared delays, not decays – see tooltip"
        assert HINT_CORRELATED == "sector may include correlated pairs that are not decays – see tooltip"
        _assert_wording(view._dissociation_tile)
    finally:
        view._view_settings.reset()
        _close_widget(view)


def test_without_a_decay_channel_the_large_number_is_the_observed_pme(tmp_path):
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._value_tile_common import format_value_with_error
    from lime_apt.app.multiplicity_view import MultiplicityView

    app = QApplication.instance() or QApplication([])
    dataset = _dataset(tmp_path, seed=9, with_parent=False)
    view = _showing(MultiplicityView())
    try:
        _start(app, view, dataset)
        assert view._dissociation_worker._count is None
        observed = view._dissociation_shown[3][3]
        mult = dataset.epos.mult
        assert observed.pme == pytest.approx(np.count_nonzero(mult > 1) / mult.size, abs=1e-15)
        assert observed.removed == {2: 0.0, 3: 0.0}
        tile = view._dissociation_tile
        assert tile.value_label.text() == format_value_with_error(observed.pme * 100, observed.pme_err * 100, "%") + " stat."
        assert tile.detail_label.text().split("\n")[0] == "no decay channel in the ranges"
        assert view.plot_parameters()["dissociation: assigned channels"] == "none (no decay channel in the ranges)"
        _assert_wording(tile)
    finally:
        view._view_settings.reset()
        _close_widget(view)


def test_tile_shows_the_sector_value_and_the_larger_events(tmp_path):
    """Issue #95: the sector value is PME' with the sector's decays taken out of doubles and
    triples (acceptance of random tracks, with the control's take-back); events of four or more ions
    have a line of their own under "Further values", marked model-dependent, and a multiplicity
    without enough partners in the control is not counted but listed with the reason. Under
    "Further values" no value of the tile is named again."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.multiplicity_view import LARGE_EVENTS_LINE, MultiplicityView

    app = QApplication.instance() or QApplication([])
    dataset = _dataset(tmp_path, seed=1, rare=True)
    view = _showing(MultiplicityView())
    second = None
    try:
        _start(app, view, dataset)
        epos = dataset.epos
        excess = off_peak_excess(epos.m_n, epos.event, epos.mult, dataset.ranges, F)
        _key, shown, acceptance, results = view._dissociation_shown
        np.testing.assert_array_equal(shown.real, excess.real)
        np.testing.assert_array_equal(shown.control, excess.control)
        expected = random_track_acceptance(dataset.ranges, F, acceptance.mass_range)
        assert acceptance == expected
        main = pme_without_dissociation(epos.mult, epos.event, excess, expected)
        every = pme_without_dissociation(epos.mult, epos.event, excess, expected, max_multiplicity=None)
        uncorrected = pme_without_dissociation(epos.mult, epos.event, excess, None, take_back=False)
        assert [r.pme for r in results[:3]] == [main.pme, every.pme, uncorrected.pme]
        assert main.removed[2] > 1000 and uncorrected.pme > main.pme
        tile = view._dissociation_tile
        assert f"whole sector excess taken out (upper estimate): {main.pme * 100:.2f} %" in tile.detail_label.text()
        tooltip = tile.toolTip()
        further = tooltip.split("\n\n")[0].split("\n")
        assert further[0] == "Further values"
        assert further[1] == f"{LARGE_EVENTS_LINE}: {every.pme * 100:.2f} % (not counted: m = 7)"
        assert LARGE_EVENTS_LINE == "incl. events of four or more ions, model-dependent"
        assert further[2].startswith("both heavier, not counted: ") and further[2].endswith("% of the doubles' excess off the peaks")
        assert len(further) == 3  # the tile's own values are not named again
        for text in ("without the assigned", "whole sector", "two other estimates"):
            assert text not in "\n".join(further)
        assert [c.label for c in every.excluded] == ["7"]
        reason = every.excluded[0].reason
        assert reason == "none of its 11 events has a partner in the control" and f"m = 7 ({reason})" in tooltip
        four = next(c for c in every.classes if c.label == "4")
        from lime_apt.core.number_format import format_number
        assert f"m = 4: {four.decays:.0f} ± {four.decays_err:.0f} in {format_number(four.events, grouped=True)} events (saturation {four.saturation:.2f})" in tooltip
        for text in ("statistical only", "From about six ions on", "8 and 9 ions", "m = 8/9", "both heavier",
                     "several times as often"):  # fmt: skip
            assert text in tooltip, text
        params = view.plot_parameters()
        assert params["dissociation: FWHM/m"] == F
        assert params["dissociation: PME whole sector excess taken out (upper estimate)"] == main.pme
        assert params["dissociation: PME incl. events of four or more ions (model-dependent)"] == every.pme
        assert params["dissociation: multiplicities not counted"] == f"7 ({reason})"
        assert params["dissociation: decays per multiplicity of four or more ions"] == f"4: {four.decays:.0f}"
        assert params["dissociation: acceptance (random tracks from peak crossings, mean)"] == expected.central
        for text in (tile.detail_label.text(), tooltip, " ".join(f"{k} {v}" for k, v in params.items())):
            assert "conservative" not in text and "quantile" not in text
        # the efficiency correction adds the corrected values; the pairs are not counted again
        view._correction_checkbox.setChecked(True)
        _wait(app, view, "_dissociation_worker", lambda: view._dissociation_shown[3][0].corrected is not None)
        assert view._dissociation_shown[1] is shown
        assert "corrected for ε = 0.80" in view._dissociation_tile.detail_label.text()
        assert view.plot_parameters()["dissociation: corrected PME whole sector excess taken out"] == view._dissociation_shown[3][0].corrected
        # grayed in a ranged variant
        view._variant_combo.setCurrentIndex(view._variant_combo.findData("ranged_only"))
        assert not view._dissociation_tile.isEnabled()
        assert "Only for the variant" in view._dissociation_tile.toolTip()
        # remembered
        second = MultiplicityView()
        assert second._dissociation_checkbox.isChecked()
    finally:
        view._view_settings.reset()
        _close_widget(view)
        _close_widget(second)


def test_tooltip_gives_the_systematics_of_the_sector_value(tmp_path):
    """Follow-up study, decision 5: the tooltip gives, as example values of the study, the span of
    the acceptance from the track geometry and the share of the sector that is pairs delayed together
    (measured datasets differ widely in both); it keeps what it said on events of four or more ions,
    "both heavier" and the explanations, and says the ± is statistical only."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.multiplicity_view import MultiplicityView

    app = QApplication.instance() or QApplication([])
    view = _showing(MultiplicityView())
    try:
        _start(app, view, _dataset(tmp_path, seed=3))
        tile = view._dissociation_tile
        tooltip = " ".join(tile.toolTip().split())
        for text in (
            "Systematics of the sector value: the acceptance",
            "differs from that of random tracks",
            "a fraction of a percentage point around its middle",
            "on some datasets they are a small share of the doubles' sector excess",
            "on others a large part of it, and of the triples'",
            "not a number of decays but of the antidiagonal correlated excess",
            "The ± of both values is statistical only",
            "decays spread evenly in α between 0.05 and 0.95",
            "without the assigned decay channels",
            "whole sector excess taken out (upper estimate)",
            "sector excess largely shared delays, not decays",
            "more than 3 times its statistical error",
            "more than a third of the doubles' excess off the peaks",
            "Pairs with both ions heavier are not counted",
            "Here channels 1: taken out",
        ):
            assert text in tooltip, text
        assert tile.value_label.text().endswith(" % stat.")
        _assert_wording(tile)
        for text in (tooltip, tile.detail_label.text(), tile.value_label.text()):
            assert "overestimat" not in text.lower() and "central" not in text
            assert "two other estimates" not in text
    finally:
        view._view_settings.reset()
        _close_widget(view)


def test_the_pme_and_corrected_pme_tiles_are_unchanged_by_the_estimate(tmp_path):
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.multiplicity_view import MultiplicityView

    app = QApplication.instance() or QApplication([])
    dataset = _dataset(tmp_path, seed=2)
    texts = []
    for on in (False, True):
        view = _showing(MultiplicityView())
        try:
            view._correction_checkbox.setChecked(True)
            view.set_dissociation_width(F)
            view._dissociation_checkbox.setChecked(on)
            view.set_dataset(dataset)
            _wait(app, view, "_worker", lambda view=view: view._last_result is not None)
            if on:
                _wait(app, view, "_dissociation_worker", lambda view=view: view._dissociation_shown is not None)
            texts.append((view._pme_tile.value_label.text(), view._corrected_pme_tile.value_label.text(),
                          np.asarray(view._last_result.event_counts).tobytes()))  # fmt: skip
        finally:
            view._view_settings.reset()
            _close_widget(view)
    assert texts[0] == texts[1]


def test_tile_gives_the_share_of_the_excess_that_is_both_heavier_and_not_counted(tmp_path):
    """Correlated tails (both ions late together, no decay) lie "both heavier": the tooltip gives
    their share of the doubles' excess off the peaks, and the sector value does not count them -- it
    stays at the observed PME; with decays only the share is small and the decays are taken out. The
    tooltip has the shares per direction."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.multiplicity_view import MultiplicityView
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])
    for name, kwargs, diagonal in (("tails", {"decays": 0, "correlated_tails": 3000}, True), ("decays", {"decays": 1500}, False)):
        m_n, mult, event = sd.dataset(40_000, seed=7, rel_fwhm=F, **kwargs)
        path = tmp_path / f"{name}.epos"
        _write_epos(path, m_n, mult, event)
        dataset = Dataset(name=path.name, epos=read_epos(path), ranges=sd.ranges(F))
        view = _showing(MultiplicityView())
        try:
            _start(app, view, dataset)
            detail = view._dissociation_tile.detail_label.text()
            _key, excess, _acceptance, results = view._dissociation_shown
            share = excess.share("both up", 0)
            further = view._dissociation_tile.toolTip().split("\n\n")[0]
            assert f"both heavier, not counted: {share * 100:.0f} % of the doubles' excess off the peaks" in further, (name, further)
            assert "both heavier" not in detail
            assert (share > 0.8) if diagonal else (share < 0.1), (name, share)
            observed = float(np.count_nonzero(dataset.epos.mult > 1) / dataset.epos.mult.size)
            taken_out = observed - results[0].pme
            assert (abs(taken_out) < 3 * results[0].pme_err) if diagonal else (taken_out > 0.01), (name, taken_out)
            tooltip = view._dissociation_tile.toolTip()
            assert "Doubles: one heavier, one lighter (the sector) " in tooltip and "both heavier " in tooltip
            assert f"both heavier {excess.value('both up', 0).value:+.0f} ({share * 100:.0f} %)" in tooltip
            params = view.plot_parameters()
            assert params["dissociation: share both heavier of the doubles' excess off the peaks"] == share
            assert params["dissociation: excess doubles both heavier"] == excess.value("both up", 0).value
        finally:
            view._view_settings.reset()
            _close_widget(view)


def test_assigned_channels_follow_the_rating_not_the_show_marks(tmp_path):
    """Issue #98: the large number takes out the channels rated track-like in "Decay channels".
    Hiding a track in the table's "Show" column does not change it, a new rating does; with no
    channel rated track-like nothing is taken out (the observed PME)."""
    import dataclasses

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.dissociation import (
        BORDERLINE,
        TRACK_LIKE,
        pme_without_assigned_channels,
    )
    from lime_apt.app.multiplicity_view import MultiplicityView
    from lime_apt.app.saxey_view import SaxeyView

    app = QApplication.instance() or QApplication([])
    dataset = _dataset(tmp_path, seed=4)
    epos = dataset.epos
    view = _showing(MultiplicityView())
    saxey = None
    try:
        saxey = _showing(SaxeyView())
        saxey.decay_result_ready.connect(view.refresh_assigned_channels)  # as the main window does
        saxey._mass_hi_spin.setValue(200.0)
        saxey.set_dataset(dataset)
        _wait_saxey(app, saxey)
        saxey._decay_panel.set_manual_width(F)
        saxey._decay_panel.set_expanded(True)
        saxey._decay_panel._compute_button.click()
        _wait_decay(app, saxey)
        _start(app, view, dataset)
        decay = saxey._decay_panel.result()
        expected = pme_without_assigned_channels(epos.mult, epos.event, decay, (1,))
        numbers, shown = view._assigned_shown
        assert numbers == (1,) and shown == expected
        tooltip = view._dissociation_tile.toolTip()
        assert "Here channels 1: taken out" in tooltip and "acceptance-corrected" in tooltip
        assert view.plot_parameters()["dissociation: assigned channels"] == "1"

        # "Show" only draws: hiding the track changes nothing, nothing is recomputed
        worker = view._dissociation_worker
        saxey._tracks_checkbox.setChecked(True)
        panel = saxey._decay_panel
        panel._table.item(panel.row_of_channel(1), 0).setCheckState(Qt.CheckState.Unchecked)
        assert saxey._track_items == []
        view.refresh_assigned_channels()
        assert view._dissociation_worker is worker

        # a new rating does: channel 1 no longer track-like, then track-like again
        key = saxey._decay_key()
        rerated = dataclasses.replace(decay, results=tuple(
            dataclasses.replace(r, channels=tuple(dataclasses.replace(c, rating=BORDERLINE) for c in r.channels))
            for r in decay.results
        ))  # fmt: skip
        for result, rating in ((rerated, BORDERLINE), (decay, TRACK_LIKE)):
            dataset.results.put(key, result)
            saxey.decay_result_ready.emit()
            _wait(app, view, "_dissociation_worker", lambda result=result: view._dissociation_shown[0][2][0] == key
                  and view._assigned_shown[0] == ((1,) if result is decay else ()))  # fmt: skip
            detail = view._dissociation_tile.detail_label.text().split("\n")
            big = view._assigned_shown[1]
            if rating == TRACK_LIKE:
                assert detail[0] == "without the assigned decay channels" and big == expected
            else:
                assert detail[0] == "no decay channel rated track-like in Decay channels"
                assert big.removed == {2: 0.0, 3: 0.0}
                assert big.pme == pytest.approx(np.count_nonzero(epos.mult > 1) / epos.mult.size, abs=1e-15)
    finally:
        view._view_settings.reset()
        _close_widget(view)
        if saxey is not None:
            saxey._view_settings.reset()
            _close_widget(saxey)


def test_one_fwhm_per_dataset_shared_by_the_tile_and_decay_channels(tmp_path):
    """Issue #98: FWHM/m exists once per dataset. Entered in "Decay channels" it shows in the tile at
    once, and the other way round; after a change, with the Saxey view hidden, the tile counts the
    channels at the new value itself (and the Saxey view shows that result from the cache), back at
    a value already counted it takes the cached result. "Auto" at either place is the estimate at
    both; another dataset starts estimated."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.analysis.decay_tracks import decay_channels
    from lime_apt.analysis.dissociation import (
        assigned_channels,
        pme_without_assigned_channels,
    )
    from lime_apt.app.decay_channels_panel import decay_result_key
    from lime_apt.app.multiplicity_view import MultiplicityView
    from lime_apt.app.saxey_view import SaxeyView

    F2 = 3.6e-3
    app = QApplication.instance() or QApplication([])
    dataset = _dataset(tmp_path, seed=5)
    epos = dataset.epos
    channels = decay_channels(dataset.effective_ranges).channels
    view = _showing(MultiplicityView())
    saxey = None

    def done_at(width):
        key = view._dissociation_done_key
        return key is not None and key[0][1] == width and view._assigned_shown is not None

    try:
        view.set_dataset(dataset)
        _wait(app, view, "_worker", lambda: view._last_result is not None)
        saxey = _showing(SaxeyView())
        saxey.decay_result_ready.connect(view.refresh_assigned_channels)  # as the main window does
        view.decay_result_ready.connect(saxey.refresh_decay_from_cache)  # as the main window does
        saxey._mass_hi_spin.setValue(200.0)
        saxey.set_dataset(dataset)
        _wait_saxey(app, saxey)

        # entered in "Decay channels": the dataset's value, shown in the tile at once
        saxey._decay_panel.set_manual_width(F)
        assert dataset.peak_width.manual == F
        assert view._dissociation_width_spin.value() == pytest.approx(F * 1e3)
        saxey._decay_panel.set_expanded(True)
        saxey._decay_panel._compute_button.click()
        _wait_decay(app, saxey)
        view._dissociation_checkbox.setChecked(True)
        assert view._dissociation_auto_button.isEnabled()
        _wait(app, view, "_dissociation_worker", lambda: done_at(F))
        first = view._assigned_shown[1]
        assert first == pme_without_assigned_channels(epos.mult, epos.event, saxey._decay_panel.result(), (1,))

        # entered in the tile: shown in "Decay channels" at once; the Saxey view hidden, the tile
        # counts the channels at the new value itself
        saxey.hide()
        view.set_dissociation_width(F2)
        assert dataset.peak_width.manual == F2
        assert saxey._decay_panel.manual_width() == F2
        assert saxey._decay_panel._width_spin.value() == pytest.approx(F2 * 1e3)
        _wait(app, view, "_dissociation_worker", lambda: done_at(F2))
        assert view._dissociation_tile.detail_label.text().startswith("without the assigned decay channels")
        counted = dataset.results.get(decay_result_key(dataset, F2, channels))
        assert counted is not None and counted.rel_fwhm == F2
        assert view._assigned_shown[1] == pme_without_assigned_channels(epos.mult, epos.event, counted, assigned_channels(counted))
        assert view._assigned_shown[1] != first
        # shown again, the Saxey view takes that result from the cache, without counting again
        worker = saxey._decay_worker
        saxey.show()
        app.processEvents()
        assert saxey._decay_worker is worker
        assert saxey._decay_panel.result() is counted

        # back to F in "Decay channels": the tile shows it at once and takes the cached result
        saxey._decay_panel.set_manual_width(F)
        assert view._dissociation_width_spin.value() == pytest.approx(F * 1e3)
        _wait(app, view, "_dissociation_worker", lambda: done_at(F))
        assert view._dissociation_worker._count is None  # nothing counted again
        assert view._assigned_shown[1] == first

        # "Auto" in the tile: the estimate at both places
        view._dissociation_auto_button.click()
        assert dataset.peak_width.manual is None
        assert saxey._decay_panel.manual_width() is None
        assert not saxey._decay_panel._auto_button.isEnabled() and not view._dissociation_auto_button.isEnabled()
        _wait(app, view, "_dissociation_worker", lambda: done_at(None))
        _wait(app, saxey, "_decay_worker", lambda: saxey._decay_panel.result() is not None
              and saxey._decay_panel.result().rel_fwhm == dataset.peak_width.value())  # fmt: skip
        estimate = dataset.peak_width.estimate.value
        assert view._dissociation_width_spin.value() == pytest.approx(estimate * 1e3, abs=0.005)
        assert saxey._decay_panel._width_spin.value() == pytest.approx(estimate * 1e3, abs=0.005)
        assert view._dissociation_tile.detail_label.text().startswith("without the assigned decay channels")

        # not remembered: another dataset starts estimated, the first keeps its value
        view.set_dissociation_width(F2)
        _wait(app, view, "_dissociation_worker", lambda: done_at(F2))
        _wait(app, saxey, "_decay_worker", lambda: saxey._decay_panel.result() is not None)
        (tmp_path / "other").mkdir()
        other = _dataset(tmp_path / "other", seed=6)
        view.set_dataset(other)
        saxey.set_dataset(other)
        assert other.peak_width.manual is None and dataset.peak_width.manual == F2
        assert saxey._decay_panel.manual_width() is None
        assert view._dissociation_width_spin.value() == view._dissociation_width_spin.minimum()  # "auto"
        _wait(app, view, "_dissociation_worker", lambda: view._dissociation_shown is not None)
        _wait(app, saxey, "_decay_worker", lambda: saxey._decay_panel.result() is not None)
        view._dissociation_width_spin.setValue(F2 * 1e3)  # the field, as the user enters it
        assert other.peak_width.manual == pytest.approx(F2) and dataset.peak_width.manual == F2
        _wait(app, view, "_dissociation_worker", lambda: done_at(pytest.approx(F2)))
        _wait(app, saxey, "_decay_worker", lambda: saxey._decay_panel.result() is not None)
    finally:
        view._view_settings.reset()
        _close_widget(view)
        if saxey is not None:
            saxey._view_settings.reset()
            _close_widget(saxey)


def test_decay_channels_table_says_the_count_per_channel_is_not_specific():
    """Decision 6: the tooltips of the columns "Doubles" and "Triples" of "Decay channels" and its
    explanation say that in a dense isotope pattern the count per channel is not specific: the sum
    over the channels is right to about 10 % on synthetic data, the split over single channels is not
    (of the decays put in, 68 % in their own channel, the rest with neighbors)."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.decay_channels_panel import (
        _DETAILS,
        PER_CHANNEL_NOTE,
        DecayChannelsPanel,
    )

    QApplication.instance() or QApplication([])
    for text in ("dense isotope pattern", "not specific", "about 10 %", "68 %", "neighbor"):
        assert text in PER_CHANNEL_NOTE, text
    assert PER_CHANNEL_NOTE in " ".join(_DETAILS.split())
    panel = DecayChannelsPanel()
    try:
        headers = {panel._table.horizontalHeaderItem(k).text(): panel._table.horizontalHeaderItem(k).toolTip()
                   for k in range(panel._table.columnCount())}  # fmt: skip
        for column in ("Doubles", "Triples"):
            assert PER_CHANNEL_NOTE in headers[column], column
    finally:
        _close_widget(panel)


def test_open_multiplicity_class_reads_as_greater_than():
    """The tooltip names the class of all larger events "m > 12", not "m = >12"."""
    from lime_apt.app.multiplicity_view import _m

    assert _m("7") == "m = 7" and _m(">12") == "m > 12"


