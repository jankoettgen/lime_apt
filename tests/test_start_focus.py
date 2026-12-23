"""At the start the keyboard focus is in the dataset list, not on the "Meta analysis" entry (issue #128).

The entry stands above the list and is the first widget of the focus chain, so Qt gave it the focus
when the window was shown, and the arrow keys went to the one-row entry instead of the datasets.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6.QtCore import Qt
from test_app import _close_widget
from test_plot_export_views import _app


def test_the_dataset_list_has_the_focus_when_the_window_is_shown():
    from lime_apt.app.main_window import MainWindow

    app = _app()
    window = MainWindow()
    try:
        window.show()
        for _ in range(10):
            app.processEvents()
        assert window.focusWidget() is window._dataset_list, type(window.focusWidget()).__name__
        # the entry is still reachable with Tab, it is just not where the focus starts
        assert window._meta_entry.focusPolicy() != Qt.FocusPolicy.NoFocus
        assert not window._meta_entry.selectedItems()  # the start does not open the meta analysis
        assert not window.meta_analysis_shown()
    finally:
        _close_widget(window)
