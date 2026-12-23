"""`packaging/guide_screenshots.py`: every shot starts as at a first start of the program, whatever
shot ran before it in the same run.

The script used one settings folder for a whole run, so a setting one shot made was there in the
shots after it: the Mass spectrum overview and ToF pictures came out with the logarithmic axis of
the shot before, the Multiplicity overview with the efficiency correction, the Saxey overview with
the significance map, the Field overview with or without the background, depending on the order.

The script runs in a process of its own here (`_in_child`), as it is meant to: it sets the
application up for its pictures (color scheme, LIME's theme, the brand palette, the number locale, the
fonts) and leaves it so, which made 15 later tests of the suite fail when it ran in the test process.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

ROOT = Path(__file__).resolve().parents[1]


def _script():
    """The screenshot script as a module (loaded once; it is not a package)."""
    if "guide_screenshots" not in sys.modules:
        spec = importlib.util.spec_from_file_location("guide_screenshots", ROOT / "packaging" / "guide_screenshots.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["guide_screenshots"] = module
        spec.loader.exec_module(module)
    return sys.modules["guide_screenshots"]


def _in_child(function: str, *args: str) -> object:
    """Call `function` of this module with `args` in a new Python process and return what it printed
    last, as JSON. The child takes the shots; the test process keeps its application as it was."""
    code = f"import sys; sys.path.insert(0, {str(ROOT / 'tests')!r}); import test_guide_screenshots as t; t.{function}(*sys.argv[1:])"
    done = subprocess.run([sys.executable, "-c", code, *args], cwd=ROOT, capture_output=True, text=True, timeout=600, check=False)
    assert done.returncode == 0, f"the child failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}"
    return json.loads(done.stdout.strip().splitlines()[-1])


def _child_log_then_overview(out: str) -> None:
    """In the child: `mass_spectrum_log`, then the overview, which records whether its axis is
    logarithmic when it starts."""
    guide = _script()
    found = []

    def overview(window):
        view = guide._select_view(window, "MassSpectrumView")
        found.append(view._log_checkbox.isChecked())
        return view

    guide.SHOTS["mass_spectrum_overview_light"] = (overview, False, "standard")
    guide.run(Path(out), ["mass_spectrum_log_light", "mass_spectrum_overview_light"])
    print(json.dumps(found))


def test_a_shot_after_one_that_switched_the_axis_to_logarithmic_starts_linear(tmp_path):
    """Two shots in one run: `mass_spectrum_log` switches the mass spectrum's y-axis to logarithmic,
    then the overview finds it linear, its default."""
    found = _in_child("_child_log_then_overview", str(tmp_path))
    assert found == [False], "the overview started with the logarithmic axis of the shot before"


def _start_state() -> dict:
    """What a new main window finds of everything LIME keeps between starts: every key of the
    settings store with its value, the explanation cards' shared state (read through the module, as
    a card reads it), and the main windows still alive (an old one keeps its datasets, their results
    and its views' state)."""
    import shiboken6
    from PySide6.QtWidgets import QApplication

    from lime_apt.app import _explanation_common
    from lime_apt.app._settings_common import make_settings
    from lime_apt.app.main_window import MainWindow

    settings = make_settings()
    return {
        "stored": {key: repr(settings.value(key)) for key in sorted(settings.allKeys())},
        "explanations open": _explanation_common._load_expanded(),
        "main windows alive": sum(
            1 for w in QApplication.topLevelWidgets() if isinstance(w, MainWindow) and shiboken6.isValid(w)
        ),
    }


def _probe(window):
    """A shot that only shows the window (its state is taken when the window is made)."""
    return window


def _child_shot_then_probe(name: str, out: str) -> None:
    """In the child: the shot `name`, then `_probe`; prints the start state of both windows."""
    guide = _script()
    from lime_apt.app.main_window import MainWindow

    starts = []
    original = MainWindow.__init__

    def recording_init(self, *args, **kwargs):
        starts.append(_start_state())
        original(self, *args, **kwargs)

    MainWindow.__init__ = recording_init
    guide.SHOTS["probe"] = (_probe, False, "standard")
    guide.run(Path(out), [name, "probe"])
    print(json.dumps(starts))


@pytest.mark.slow
@pytest.mark.parametrize("name", list(_script().SHOTS))
def test_a_shot_leaves_nothing_to_the_shot_after_it(name, tmp_path):
    """Every shot, then a probe in the same run: the probe's main window starts in the state the first
    window of the run started in (`_start_state`). Together over all shots this is the order
    independence of a run: a shot finds nothing of any shot before it, so it comes out the same in
    any order and with `--only`. Compared on the state, not on the pictures: cheaper, and free of the
    pictures' own noise (Saxey decay channels, the export dialog).

    Slow (`-m slow`): it takes every shot once, about as long as a run of the script (minutes); one
    case per shot keeps each below the faulthandler's 60 s."""
    starts = _in_child("_child_shot_then_probe", name, str(tmp_path))
    assert len(starts) == 2
    first, probe = starts
    assert probe == first, f"{name} left to the next shot: {_difference(first, probe)}"


def _difference(first: dict, later: dict) -> dict:
    """What differs between two start states, for the failure message."""
    stored = {
        key: (first["stored"].get(key), later["stored"].get(key))
        for key in sorted(set(first["stored"]) | set(later["stored"]))
        if first["stored"].get(key) != later["stored"].get(key)
    }
    other = {key: (first[key], later[key]) for key in first if key != "stored" and first[key] != later[key]}
    return {"stored": stored, **other}
