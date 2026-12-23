"""The translucent tube of the cylinder ROI is drawn evenly (issue #135).

The tube writes the depth buffer and was drawn in the order of its triangles: where the far wall
came first a pixel got two translucent layers, where the near wall came first only one -- lengthwise
stripes along the facets. Rendered here without showing the widget (a window of its own is not needed)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph.opengl")

from test_app import _close_widget
from test_interface_isosurface import _app

from lime_apt.analysis.cylinder import Cylinder


def _tube_row(azimuth: float, elevation: float) -> np.ndarray:
    """The red channel along a row of pixels across the middle of a red tube on black, clear of its
    silhouette; only the tube is drawn."""
    import pyqtgraph.opengl as gl

    from lime_apt.app._cylinder_roi import CylinderRoiItems

    _app()
    view = gl.GLViewWidget()
    try:
        view.resize(400, 400)
        view.setBackgroundColor((0, 0, 0))
        view.opts.update(fov=1.0, distance=2300.0, azimuth=azimuth, elevation=elevation)
        items = CylinderRoiItems(view, -0.5)
        items.set_colors((1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        items.set_cylinder(Cylinder((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 6.0, 30.0), False)
        items.set_visible(True)
        for item in (items._lines, items._markers, items._center, items._arrow):
            item.setVisible(False)
        image = view.grabFramebuffer()
        width, height = image.width(), image.height()
        row = np.array([image.pixelColor(x, height // 2).red() for x in range(width)])
        inside = np.flatnonzero(row > 0)
        assert inside.size > width // 5, "the tube is not drawn"
        margin = inside.size // 20
        return row[inside[0] + margin : inside[-1] - margin]
    finally:
        _close_widget(view)


@pytest.mark.parametrize(("azimuth", "elevation"), [(0.0, 0.0), (7.0, 0.0), (100.0, 20.0), (200.0, -30.0)])
def test_the_tube_has_no_stripes_along_its_facets(azimuth, elevation):
    row = _tube_row(azimuth, elevation)
    assert np.ptp(row) <= 1, sorted(set(row.tolist()))
    two_layers = 255 * (1 - (1 - 0.16) ** 2)  # the far and the near wall, each of opacity 0.16
    assert abs(float(row.mean()) - two_layers) <= 2
