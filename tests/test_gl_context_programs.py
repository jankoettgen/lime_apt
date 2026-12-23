"""GL errors of the interface view's items in a second GL context, and the zero-length rod (issue
#77).

pyqtgraph compiles a shader program once and uses it in every GL context: `GLScatterPlotItem`
and `GLLinePlotItem` keep it on the class, `GLMeshItem` on a shared `ShaderProgram`. A 3D view in
a window of its own -- as in the tests, where every view is one -- has a context of its own, and
`glUseProgram` / `glGetAttribLocation` then fail with the other context's program (GL error 1281,
"invalid value"); pyqtgraph catches the error and prints it, the item is not drawn. A full run
on Windows printed 73 such tracebacks (62 from the isosurface points, 11 from the fitted plane).
In the app all 3D views share one window and context, and the error does not occur. The axis rods
had the same fault (issue #67, `RodItem`).

What drawing reports is collected from every channel: pyqtgraph's tracebacks (printed to
stderr), Python warnings, exceptions nobody catches (`sys.unraisablehook`) and Qt's messages.
"""

from __future__ import annotations

import io
import sys
import warnings
from contextlib import contextmanager

import numpy as np
import pytest
from test_app import _close_widget

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@contextmanager
def drawing_problems():
    """What is reported while the block runs: a list of texts, filled when the block ends."""
    from PySide6.QtCore import QtMsgType, qInstallMessageHandler

    problems: list[str] = []
    stderr = io.StringIO()
    old_stderr, old_hook = sys.stderr, sys.unraisablehook

    def unraisable(info):
        problems.append(f"unraisable: {info.exc_type.__name__}: {info.exc_value}")

    def qt_message(kind, _context, message):
        if kind in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
            problems.append(f"Qt {kind.name}: {message}")

    sys.stderr = stderr
    sys.unraisablehook = unraisable
    previous_handler = qInstallMessageHandler(qt_message)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            yield problems
    finally:
        qInstallMessageHandler(previous_handler)
        sys.stderr, sys.unraisablehook = old_stderr, old_hook
    problems += [f"warning: {w.category.__name__}: {w.message} ({w.filename}:{w.lineno})" for w in caught]
    text = stderr.getvalue()
    if text.strip():
        problems.append("stderr: " + text.strip())


def _interface_view(tmp_path, name):
    """An interface view in a window of its own, its isosurface points, fitted plane and ROI box
    set and shown, so that every GL item it has draws."""
    import pyqtgraph.opengl as gl  # noqa: F401  (the GL items are created by the view)

    from lime_apt.app.interface_view import InterfaceView

    view = InterfaceView()
    view.setWindowTitle(name)
    view.resize(900, 700)
    view.show()
    rng = np.random.default_rng(0)
    view._points_item.setData(pos=rng.random((50, 3)).astype(np.float32) * 10)
    view._plane_item.setMeshData(vertexes=np.array([[0, 0, 5], [10, 0, 5], [10, 10, 5], [0, 10, 5]], dtype=float), faces=np.array([[0, 1, 2], [0, 2, 3]]))
    view._plane_item.setVisible(True)
    view._arrow_item.set_arrows([[5.0, 5.0, 5.0]], [[0.0, 0.0, 1.0]], 4.0)  # the direction arrows (issue #117)
    view._arrow_item.set_wanted(True)
    view._roi_box_item.setVisible(True)
    for _ in range(5):
        _app().processEvents()
    return view


def test_the_interface_views_gl_items_draw_without_errors_in_a_second_context(tmp_path):
    """Two interface views, each in a window (and GL context) of its own, as the tests show them:
    drawing both reports nothing -- no GLError traceback from the isosurface points, the fitted
    plane or the ROI box, no warning, nothing from Qt."""
    _app()
    first = second = None
    try:
        first = _interface_view(tmp_path, "first")
        first._gl_view.grabFramebuffer()  # compiles pyqtgraph's programs in the first context
        with drawing_problems() as problems:
            second = _interface_view(tmp_path, "second")
            for view in (second, first, second):
                view._gl_view.grabFramebuffer()
                _app().processEvents()
        assert not problems, "\n".join(problems)
    finally:
        _close_widget(second)
        _close_widget(first)


def test_the_interface_views_gl_items_are_drawn_in_a_second_context(tmp_path):
    """Not only no error: the points are drawn in the second view as in the first (pyqtgraph
    catches the error and leaves the item out). Measured against the same view with the points
    hidden."""
    _app()
    first = second = None
    try:
        first = _interface_view(tmp_path, "first")
        first._gl_view.grabFramebuffer()
        second = _interface_view(tmp_path, "second")
        second._points_item.setData(pos=np.zeros((1, 3), dtype=np.float32), size=60.0, color=(1.0, 0.0, 0.0, 1.0))
        second._plane_item.setVisible(False)
        second._roi_box_item.setVisible(False)
        second._volume_item.setVisible(False)
        second._gl_view.setCameraPosition(pos=pg_vector(0, 0, 0), distance=20)
        with_points = _pixels(second._gl_view.grabFramebuffer())
        second._points_item.setVisible(False)
        without = _pixels(second._gl_view.grabFramebuffer())
        red = (with_points[:, :, 0] > 200) & (with_points[:, :, 1] < 80) & (with_points[:, :, 2] < 80)
        assert red.sum() > 100 and not ((without[:, :, 0] > 200) & (without[:, :, 1] < 80)).any(), (
            f"the point is not drawn in the second context ({red.sum()} red pixels)"
        )
    finally:
        _close_widget(second)
        _close_widget(first)


def pg_vector(x, y, z):
    from PySide6.QtGui import QVector3D

    return QVector3D(x, y, z)


def _pixels(image) -> np.ndarray:
    from PySide6.QtGui import QImage

    image = image.convertToFormat(QImage.Format.Format_RGB32)
    raw = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
    return raw[:, : image.width() * 4].reshape(image.height(), image.width(), 4)[:, :, 2::-1].astype(int)


@pytest.mark.parametrize(("module", "name"), [("pme_volume_view", "PmeVolumeView"), ("interface_view", "InterfaceView")])
def test_the_volume_is_drawn_without_errors_in_a_second_context(tmp_path, module, name):
    """The volume (`AdjustableInterpolationVolumeItem`) caches its program per interpolation
    strength, not per GL context (issue #77, open point 2): each 3D view twice, each in a window of
    its own, with its volume computed. The volume of the second is drawn -- its picture differs
    from the same view with the volume hidden -- and drawing reports nothing."""
    from test_plot_export_views import _built_view

    def dense(view) -> None:
        """Every voxel valid, at the middle of the colormap, opaque: the small synthetic dataset
        leaves nearly every voxel below the minimum occupancy, so its volume shows nothing (the
        measure found 0 pixels in the first window too)."""
        item = view._volume_item
        assert item._idx is not None, "no volume computed"
        item.set_volume(np.full(item._idx.shape, 128, dtype=item._idx.dtype), np.ones(item._valid.shape, dtype=bool))
        item.set_alpha(255)

    def volume_pixels(view) -> int:
        """How many pixels hiding the volume changes."""
        with_volume = _pixels(view._gl_view.grabFramebuffer())
        view._volume_item.setVisible(False)
        without = _pixels(view._gl_view.grabFramebuffer())
        view._volume_item.setVisible(True)
        return int((np.abs(with_volume - without).sum(axis=2) > 30).sum())

    views = []
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
    try:
        views.append(_built_view(tmp_path / "a", module, name))
        dense(views[0])
        drawn_first = volume_pixels(views[0])  # the programs compiled in the first context
        assert drawn_first > 500, f"{name}: the measure sees no volume even in the first window ({drawn_first})"
        with drawing_problems() as problems:
            views.append(_built_view(tmp_path / "b", module, name))
            dense(views[1])
            drawn_second = volume_pixels(views[1])
            views[0]._gl_view.grabFramebuffer()
            views[1]._gl_view.grabFramebuffer()
            _app().processEvents()
        assert drawn_second > 0.5 * drawn_first, f"{name}: the volume is not drawn in the second context ({drawn_second} pixels against {drawn_first} in the first)"
        assert not problems, "\n".join(problems)
    finally:
        for view in reversed(views):
            _close_widget(view)


def test_a_rod_of_length_zero_is_left_out_without_nan():
    """`rod_mesh` with a segment of length zero (start == end; e.g. an axis of a sample without
    extent, seen as "invalid value encountered in divide" in `test_window_size`): no warning,
    every vertex finite, and the rod -- which has no direction and no extent -- left out, the
    others as without it."""
    from lime_apt.app._gl_volume_common import ROD_SIDES, rod_mesh

    good = np.array([[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], [[1.0, 2.0, 3.0], [1.0, 2.0, 9.0]]])
    zero = np.array([[[4.0, 4.0, 4.0], [4.0, 4.0, 4.0]]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # "invalid value encountered in divide" fails the test
        with np.errstate(all="warn"):
            vertices, faces = rod_mesh(np.concatenate([good[:1], zero, good[1:]]), 0.1)
    assert np.isfinite(vertices).all()
    expected_vertices, expected_faces = rod_mesh(good, 0.1)
    assert vertices.shape == expected_vertices.shape and faces.shape == expected_faces.shape
    np.testing.assert_array_equal(vertices, expected_vertices)
    np.testing.assert_array_equal(faces, expected_faces)
    assert faces.shape[0] == 2 * 2 * ROD_SIDES
    only_zero_vertices, only_zero_faces = rod_mesh(zero, 0.1)
    assert only_zero_vertices.shape == (0, 3) and only_zero_faces.shape == (0, 3)


def test_the_direction_arrows_are_drawn_in_a_second_context(tmp_path):
    """The arrows are a `ContextMeshItem`: in the second view they are drawn as in the first, measured
    against the same view with them hidden (pyqtgraph leaves an item out that fails to draw)."""
    _app()
    first = second = None
    try:
        first = _interface_view(tmp_path, "first")
        first._gl_view.grabFramebuffer()
        second = _interface_view(tmp_path, "second")
        second._plane_item.setVisible(False)
        second._points_item.setVisible(False)
        second._roi_box_item.setVisible(False)
        second._volume_item.setVisible(False)
        second._arrow_item.set_arrows([[0.0, 0.0, -2.0]], [[0.0, 0.0, 1.0]], 4.0)
        second._gl_view.setCameraPosition(pos=pg_vector(0, 0, 0), distance=14)
        with_arrows = _pixels(second._gl_view.grabFramebuffer())
        second._arrow_item.set_wanted(False)
        without = _pixels(second._gl_view.grabFramebuffer())
        assert (np.abs(with_arrows - without).sum(axis=2) > 60).sum() > 100
    finally:
        _close_widget(second)
        _close_widget(first)
