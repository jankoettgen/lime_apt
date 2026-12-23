"""Opening the user guide in the web browser (issue #118).

The guide is one HTML page, `docs/user_guide/index.html`, built from `docs/user_guide.md` by
`packaging/build_user_guide.py`. An installed program has it as package data
(`lime_apt/user_guide/index.html`: the wheel's `force-include`, the `datas` of `packaging/lime.spec`), a
checkout under `docs/user_guide/`; `guide_page` looks in both, in that order.

Help -> User guide opens the page; F1 and the link at the end of a tab's explanation card open it at
the chapter of the tab (`CodeReference.guide`, an anchor of the guide). A `file:` URL with a
fragment does not reliably keep the fragment on its way to the browser: on Windows
`QDesktopServices.openUrl` hands it to the shell, which opens the *file*. So an anchor is opened
through a small page of its own in the cache folder, `<anchor>.html`, that forwards to
`index.html#<anchor>` (a meta refresh, and `location.replace` for browsers that keep the history
clean with it); the guide itself is opened directly.

No analysis logic here (see "Code conventions" in CONTRIBUTING.md).
"""

from __future__ import annotations

import html
import json
import logging
from pathlib import Path

from PySide6.QtCore import QStandardPaths, QUrl
from PySide6.QtGui import QDesktopServices

import lime_apt

log = logging.getLogger(__name__)

PAGE_NAME = "index.html"
# lime_apt/user_guide/ of an installed package, docs/user_guide/ of a checkout.
PACKAGE_FOLDER = Path(lime_apt.__file__).resolve().parent / "user_guide"
CHECKOUT_FOLDER = Path(__file__).resolve().parents[3] / "docs" / "user_guide"
LINK_PREFIX = "guide:"


def guide_page() -> Path | None:
    """The guide's page, or None if neither the package nor the checkout has one."""
    for folder in (PACKAGE_FOLDER, CHECKOUT_FOLDER):
        page = folder / PAGE_NAME
        if page.is_file():
            return page
    return None


def forward_folder() -> Path:
    """Where the forwarding pages are written: the application's cache folder."""
    return Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)) / "user_guide"


def guide_url(anchor: str | None = None) -> QUrl | None:
    """The URL that opens the guide at `anchor` (None: at its beginning); None without a guide."""
    page = guide_page()
    if page is None:
        return None
    target = QUrl.fromLocalFile(str(page))
    if not anchor:
        return target
    target.setFragment(anchor)
    encoded = bytes(target.toEncoded()).decode("ascii")
    folder = forward_folder()
    folder.mkdir(parents=True, exist_ok=True)
    forward = folder / f"{anchor}.html"
    forward.write_text(
        "<!DOCTYPE html>\n<html lang=\"en-US\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<title>LIME user guide</title>\n"
        f"<meta http-equiv=\"refresh\" content=\"0; url={html.escape(encoded, quote=True)}\">\n"
        f"<script>location.replace({json.dumps(encoded)});</script>\n</head>\n"
        f"<body><p><a href=\"{html.escape(encoded, quote=True)}\">LIME user guide</a></p></body>\n</html>\n",
        encoding="utf-8",
        newline="\n",
    )
    return QUrl.fromLocalFile(str(forward))


def _open_url(url: QUrl) -> bool:
    """`QDesktopServices.openUrl`; a function of its own so that tests can stand in for the browser."""
    return QDesktopServices.openUrl(url)


def open_guide(anchor: str | None = None) -> bool:
    """Open the guide in the default browser, at `anchor` if given. False (and a warning in the
    log) if the program has no guide or the browser could not be started."""
    try:
        url = guide_url(anchor)
    except OSError:
        log.warning("Could not write the page that opens the user guide at %r", anchor, exc_info=True)
        url = guide_url(None)
    if url is None:
        log.warning("The user guide was not found (looked in %s and %s)", PACKAGE_FOLDER, CHECKOUT_FOLDER)
        return False
    if not _open_url(url):
        log.warning("Could not open the user guide (%s)", url.toString())
        return False
    return True


def guide_link(anchor: str) -> str:
    """The href of a link in rich text that opens the guide at `anchor` (`open_guide_link`)."""
    return LINK_PREFIX + anchor


def open_guide_link(link: str) -> bool:
    """The slot for `linkActivated` of a label with `guide_link` links."""
    if link.startswith(LINK_PREFIX):
        return open_guide(link.removeprefix(LINK_PREFIX))
    return False
