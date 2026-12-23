"""3D views without a usable OpenGL (issue #63): a notice instead of the 3D image, the profile and
proxigram beside it work, the export of the 3D image is locked, nothing crashes."""

from __future__ import annotations

import logging

import pytest
from gui_helpers import show_at
from test_app import _close_widget, _settle_layout
from test_color_bar_3d import _interface_view, _pme_view

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

NOTICE = (
    "The 3D view needs OpenGL, which is not available here (e.g. Remote Desktop or a virtual machine). "
    "All other views work."
)


@pytest.fixture
def no_opengl(monkeypatch):
    from lime_apt.app import _opengl

    monkeypatch.setattr(_opengl, "opengl_problem", lambda: "simulated: no OpenGL")
    monkeypatch.setattr(_opengl, "_logged", False)


def _build(kind):
    from lime_apt.app.pme_volume_view import PmeVolumeView  # noqa: F401

    view, result, _widget = _pme_view() if kind == "pme" else _interface_view()
    show_at(view, 1200, 900)
    view._on_result(result)
    return view


@pytest.mark.parametrize("kind", ["pme", "interface"])
def test_without_opengl_a_view_shows_a_notice_and_locks_the_export_of_the_image(kind, no_opengl, caplog):
    from lime_apt.app._plot_export import exportable_plots

    with caplog.at_level(logging.WARNING, logger="lime_apt.opengl"):
        view = _build(kind)
    try:
        holder = view._gl_holder
        assert holder.currentWidget() is holder.notice and holder.notice.isVisible()
        assert holder.notice.text() == NOTICE
        assert not view._gl_view.isVisible()
        entry = next(e for e in exportable_plots(view) if e.is_gl)
        assert not entry.button.isEnabled() and entry.button.toolTip() == NOTICE
        assert entry.button.isVisible()  # on the notice, where the image would have been
        assert entry.disabled_reason == NOTICE
        # the profile / proxigram next to it is exported as before
        other = next(e for e in exportable_plots(view) if not e.is_gl)
        assert other.disabled_reason is None and other.button.isEnabled()
        # the right-click entry of the color bar is locked too
        from lime_apt.app._plot_export import _scene_export

        scene_export = _scene_export(view._color_bar.scene())
        scene_export.context_menus(None)
        assert not scene_export.action.isEnabled() and scene_export.action.toolTip() == NOTICE
        assert sum("notice instead of the image" in r.getMessage() for r in caplog.records) == 1
    finally:
        _close_widget(view)


def test_the_profile_still_computes_without_opengl(no_opengl):
    """The 3D PME view computes its profile from the same worker as the volume."""
    view = _build("pme")
    try:
        _settle_layout(view._plots_widget, view._color_bar)
        assert view._last_result is not None
        x, y = view._profile_curve.getData()
        assert len(x) > 1 and len(y) > 0
    finally:
        _close_widget(view)


@pytest.mark.parametrize("kind", ["pme", "interface"])
def test_with_opengl_the_image_is_shown_and_the_export_is_not_locked(kind):
    from lime_apt.app import _opengl
    from lime_apt.app._plot_export import exportable_plots

    if _opengl.opengl_problem() is not None:
        pytest.skip("this machine has no usable OpenGL")
    view = _build(kind)
    try:
        assert view._gl_holder.currentWidget() is view._gl_view
        entry = next(e for e in exportable_plots(view) if e.is_gl)
        assert entry.disabled_reason is None
    finally:
        _close_widget(view)
