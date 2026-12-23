"""Single factory for the app's `QSettings`, so a test can redirect every settings-backed
feature at once by controlling `QSettings.setDefaultFormat`/`setPath`.

`QSettings(organization, application)` (the two-argument constructor) always uses
`NativeFormat` regardless of `setDefaultFormat` -- confirmed empirically, not just from the
Qt docs: with `setDefaultFormat(IniFormat)` and `setPath(IniFormat, UserScope, tmp_path)`
both already in effect, `QSettings("lime-apt", "lime-apt").fileName()` still came back as
`\\HKEY_CURRENT_USER\\Software\\lime-apt\\lime-apt` (`format()` `NativeFormat`), so every
test run using that constructor was reading and writing the real per-user registry, not a
throwaway store. Only the no-argument `QSettings()` constructor -- which reads
`QCoreApplication.organizationName()`/`applicationName()` instead of taking them as
arguments -- respects `setDefaultFormat`/`setPath`. Every settings user in this app must
therefore go through `make_settings()` below rather than constructing `QSettings` directly
with the organization/application name.

The user's real store is used only once the application carries the names `main()` gives it
(`ORGANIZATION`, `APPLICATION`). A bare `QApplication`, as a script or a study builds one, is named
after the executable ("python"): its settings would otherwise land, and persist, beside the real
ones (`HKCU\\Software\\lime-apt\\python` on Windows). Without those names `make_settings()`
therefore hands out a throwaway store of the process instead, and logs that once. A script that
builds views calls `isolate_settings()` first (as every study script does): the names
set, and the store in a temporary folder of its own.
"""

from __future__ import annotations

import atexit
import logging
import shutil
import tempfile
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QSettings

log = logging.getLogger(__name__)

ORGANIZATION = "lime-apt"
APPLICATION = "lime-apt"


_throwaway_folder: str | None = None  # the store of a process without the app's names
_store_generation = 0  # raised by `isolate_settings`: see `store_generation`


def store_generation() -> int:
    """A number that changes whenever `isolate_settings` puts the settings into another store. What a
    module keeps in memory of a setting (`_explanation_common`'s shared state) is of the store of the
    number it was read under, and read again under another: a script that gives every step a store of
    its own (`packaging/guide_screenshots.py`) and the tests (one per test) start from that store."""
    return _store_generation


def make_settings() -> QSettings:
    """Return the app's `QSettings`, via the no-argument constructor so a test fixture can redirect it.

    Only with the names `main()` sets (`ORGANIZATION`, `APPLICATION`; `isolate_settings` sets
    them too); otherwise a throwaway store of this process, removed when it ends, never the
    user's (module docstring).
    """
    if QCoreApplication.organizationName() == ORGANIZATION and QCoreApplication.applicationName() == APPLICATION:
        return QSettings()
    global _throwaway_folder
    if _throwaway_folder is None:
        _throwaway_folder = tempfile.mkdtemp(prefix="lime-apt-settings-")
        atexit.register(shutil.rmtree, _throwaway_folder, ignore_errors=True)
        log.warning(
            "Application named %r/%r, not %r/%r: settings go to a throwaway store in %s, not the user's",
            QCoreApplication.organizationName(), QCoreApplication.applicationName(), ORGANIZATION, APPLICATION,
            _throwaway_folder,
        )  # fmt: skip
    return QSettings(str(Path(_throwaway_folder) / "settings.ini"), QSettings.Format.IniFormat)


def isolate_settings(folder: str | Path | None = None) -> Path:
    """Give the application the names of `main()` and put its settings (`make_settings`) into
    INI files under `folder` (a new temporary folder if None), never into the user's store: for
    scripts that build views, and for the tests. A temporary folder is removed when the process
    ends. Returns the folder."""
    if folder is None:
        folder = tempfile.mkdtemp(prefix="lime-apt-settings-")
        atexit.register(shutil.rmtree, folder, ignore_errors=True)
    folder = Path(folder)
    global _store_generation
    _store_generation += 1
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(folder))
    QCoreApplication.setOrganizationName(ORGANIZATION)
    QCoreApplication.setApplicationName(APPLICATION)
    return folder


# -- keys -------------------------------------------------------------------
#
# Every settings key the app uses, in one place. Changing a value orphans whatever users
# already have stored under the old one.

EXPLANATION_EXPANDED = "explanation_expanded"  # CollapsibleExplanation's shared state

LAST_EPOS_DIR = "files/last_epos_dir"
LAST_RRNG_DIR = "files/last_rrng_dir"
RECENT_FILES = "files/recent"  # a QSettings array of RECENT_EPOS/RECENT_RRNG entries
RECENT_EPOS = "epos"
RECENT_RRNG = "rrng"  # empty if the dataset was last loaded without a range file

WINDOW_GEOMETRY = "window/geometry"  # QRect, the normal (non-maximized) geometry
WINDOW_MAXIMIZED = "window/maximized"
LEFT_COLUMN_WIDTH = "window/left_column_width"
LEFT_COLUMN_SPLIT = "window/left_column_split"  # dataset list vs. species selector
ACTIVE_VIEW = "window/active_view"  # the class name of the view open last (issue #92)
ACTIVE_TAB = "window/active_tab"  # the title of that tab, as stored up to 0.17.0; read, never written
VIEW_SPLITTERS = "window/view_splitters"  # group: one QSplitter.saveState() per view splitter
SETTINGS_GROUPS = "window/settings_groups"  # group: open (true) or closed per settings group of a view (#113)

MAX_RECENT_FILES = 8

# The analysis settings a view remembers (`_view_settings.ViewSettings`): one group per schema
# version and view class, one JSON-encoded value per setting. Raising the schema version leaves
# everything stored under the old one unread (and logged once per view as ignored).
VIEW_SETTINGS = "view_settings"
VIEW_SETTINGS_SCHEMA = 1


# Views whose class was renamed (old name -> new), whose stored settings and splitter states move to the
# new name (`migrate_renamed_views`): "Correlation histogram" became "Correlations" (issue #92).
RENAMED_VIEWS = {"CorrelationHistogramView": "CorrelationsView"}


def migrate_renamed_views(settings: QSettings | None = None) -> int:
    """Move what is stored under the old class name of a renamed view (`RENAMED_VIEWS`) to the new one:
    the analysis settings (`view_settings/v<N>/<name>/...`, every schema version present), the splitter
    states (`window/view_splitters/<name>/...`) and the view open last (`ACTIVE_VIEW`). The old entries
    are removed afterwards, so this happens once; it is logged once per group moved. A key the new name
    already has is kept (the old value is dropped). Idempotent and cheap: a store without old entries
    is only looked at. Returns the number of keys moved."""
    settings = settings if settings is not None else make_settings()
    moved = 0
    for old, new in RENAMED_VIEWS.items():
        settings.beginGroup(VIEW_SETTINGS)
        versions = settings.childGroups()
        settings.endGroup()
        groups = [(f"{VIEW_SETTINGS}/{v}/{old}", f"{VIEW_SETTINGS}/{v}/{new}") for v in versions]
        groups.append((f"{VIEW_SPLITTERS}/{old}", f"{VIEW_SPLITTERS}/{new}"))
        for source, target in groups:
            settings.beginGroup(source)
            keys = settings.allKeys()
            settings.endGroup()
            if not keys:
                continue
            for key in keys:
                if not settings.contains(f"{target}/{key}"):
                    settings.setValue(f"{target}/{key}", settings.value(f"{source}/{key}"))
            settings.remove(source)
            moved += len(keys)
            log.info("settings: %s moved to %s (%d keys; the view was renamed)", source, target, len(keys))
        if settings.value(ACTIVE_VIEW) == old:
            settings.setValue(ACTIVE_VIEW, new)
            moved += 1
    if moved:
        settings.sync()
    return moved


# The splits of these views that older versions stored are not read any more (issue #149): they were the
# program's own splits, saved as laid out, and not the user's; a stored one beat the width the table's
# columns need. Done once per settings store (`SPLIT_STATES_VERSION`).
SPLIT_STATES_VERSION_KEY = "window/split_states_version"
SPLIT_STATES_VERSION = 149
SPLITS_DISCARDED_FOR = ("InterfaceView", "SaxeyView")


def discard_splits_before_issue_149(settings: QSettings | None = None) -> int:
    """Remove the stored splits of the Interface and the Saxey view (their splitter states and the Saxey
    section's split) once, and note it, so that a split saved from now on -- one the user moved -- is
    kept. The other views keep theirs. Returns the number of keys removed; logged when there were any."""
    settings = settings if settings is not None else make_settings()
    if settings.value(SPLIT_STATES_VERSION_KEY, 0, type=int) >= SPLIT_STATES_VERSION:
        return 0
    removed = 0
    for name in SPLITS_DISCARDED_FOR:
        group = f"{VIEW_SPLITTERS}/{name}"
        settings.beginGroup(group)
        count = len(settings.allKeys())
        settings.endGroup()
        if count:
            settings.remove(group)
            removed += count
            log.info("settings: %s discarded (%d keys; a split the program laid out, not the user's)", group, count)
    settings.setValue(SPLIT_STATES_VERSION_KEY, SPLIT_STATES_VERSION)
    settings.sync()
    return removed


def view_splitter_key(view_name: str, index: int) -> str:
    """Key for the `index`-th `QSplitter` inside a view of class `view_name`."""
    return f"{VIEW_SPLITTERS}/{view_name}/{index}"


def settings_group_key(view_name: str, group: str) -> str:
    """Key for whether the collapsible settings group `group` of the view `view_name` is open
    (`_settings_group.SettingsGroup`). Not among the analysis settings (`view_settings_group`): a
    reset of those leaves it alone."""
    return f"{SETTINGS_GROUPS}/{view_name}/{group}"


def view_display_splits_key(view_name: str) -> str:
    """Key for the splits a view of class `view_name` keeps per display (JSON, display -> pane
    sizes; `PmeVolumeView.display_splits`), beside its splitters' states."""
    return f"{VIEW_SPLITTERS}/{view_name}/displays"


def view_settings_group(view_name: str, schema: int = VIEW_SETTINGS_SCHEMA) -> str:
    """Group holding the remembered analysis settings of a view of class `view_name`."""
    return f"{VIEW_SETTINGS}/v{schema}/{view_name}"


# -- recent files -------------------------------------------------------------


def updated_recent_files(
    entries: list[tuple[str, str]], epos: str, rrng: str
) -> list[tuple[str, str]]:
    """`entries` with `(epos, rrng)` moved to the front (replacing any older entry for the same
    .epos file, whatever range file it had), cut to `MAX_RECENT_FILES`."""
    rest = [entry for entry in entries if entry[0] != epos]
    return [(epos, rrng), *rest][:MAX_RECENT_FILES]


def read_recent_files(settings: QSettings) -> list[tuple[str, str]]:
    """The stored recent-files list, most recent first, as `(epos, rrng)` path strings."""
    entries = []
    count = settings.beginReadArray(RECENT_FILES)
    for i in range(count):
        settings.setArrayIndex(i)
        epos = str(settings.value(RECENT_EPOS, "") or "")
        if epos:
            entries.append((epos, str(settings.value(RECENT_RRNG, "") or "")))
    settings.endArray()
    return entries[:MAX_RECENT_FILES]


def write_recent_files(settings: QSettings, entries: list[tuple[str, str]]) -> None:
    settings.remove(RECENT_FILES)
    settings.beginWriteArray(RECENT_FILES, len(entries))
    for i, (epos, rrng) in enumerate(entries):
        settings.setArrayIndex(i)
        settings.setValue(RECENT_EPOS, epos)
        settings.setValue(RECENT_RRNG, rrng)
    settings.endArray()
