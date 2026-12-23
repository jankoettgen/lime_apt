"""The user guide as one HTML page that reads offline (issue #118).

    uv run --group docs python packaging/build_user_guide.py           # write docs/user_guide/index.html
    uv run --group docs python packaging/build_user_guide.py --check   # fail if it is not current

The source is `docs/user_guide.md` (readable on its own, e.g. in the repository); the page is
`docs/user_guide/index.html`, beside the pictures in `docs/user_guide/img/`. The page is committed
with the source, so a checkout has it too (`lime_apt.app._user_guide` looks for it there and in the
installed package); `tests/test_user_guide.py` builds it again and fails, naming this command, when
the committed page is not what the source gives.

- No JavaScript, no web font, no CDN. Formulas are converted from the LaTeX of the Markdown
  (`$...$`, `$$...$$`) to MathML, which current browsers draw themselves.
- Light and dark follow the browser (`prefers-color-scheme`).
- Anchors are the explicit `<a id="...">` of the Markdown, not slugs of the headings: a heading can
  be renamed without breaking a link from the program. The contents column lists the chapters and
  appendices; a chapter of a tab starts with a line of links to its six parts (`PARTS`), added here,
  not in the Markdown.
- The build fails on an internal link without a target, on an anchor given twice, and on a link to
  another file (the page is read on its own, away from the repository).
- A study or other file of the repository is linked relative to `docs/` in the Markdown
  (`[...](../studies/issue109_isosurface/README.md)`, which works in the repository's own view of the
  Markdown) and becomes a link into the public repository on the page: `REPOSITORY_FILES_URL` plus
  the path. Set that constant to a release tag to link the files of that release. The build fails
  when such a file does not exist.

Build dependencies (dependency group `docs`, not in the program): markdown-it-py (MIT), mdurl (MIT),
mdit-py-plugins (MIT), latex2mathml (MIT).
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

import latex2mathml.converter
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "user_guide.md"
PAGE = ROOT / "docs" / "user_guide" / "index.html"
COMMAND = "uv run --group docs python packaging/build_user_guide.py"
# Where a link into the repository (`../studies/...` in the Markdown) points on the page; ends with
# "/". For a release, replace "main" by its tag (e.g. ".../blob/v0.17.0/").
REPOSITORY_FILES_URL = "https://github.com/jankoettgen/lime_apt/blob/v1.0.0/"

ANCHOR = re.compile(r'<a id="([\w-]+)"></a>')
ANCHOR_BEFORE_HEADING = re.compile(r'^<a id="([\w-]+)"></a>\n\n(#{2,6}) (.+)$', re.MULTILINE)
INTERNAL_LINK = re.compile(r'href="#([\w-]+)"')
FILE_LINK = re.compile(r'href="(?!#|https?://|mailto:)([^"]+)"')
REPOSITORY_LINK = re.compile(r'href="\.\./([^"#]+)((?:#[^"]*)?)"')
IMAGE_DIR = 'src="user_guide/img/'
# The six parts of a tab's chapter: anchor suffix and the text of its link.
PARTS = (
    ("what", "What it shows"),
    ("how", "How to use it"),
    ("settings", "Settings"),
    ("reading", "Reading the result"),
    ("method", "Method details"),
    ("export", "Export"),
)
CHAPTER_HEADING = re.compile(r'^(<a id="([\w-]+)"></a>\n\n## .+\n)', re.MULTILINE)

CSS = """
:root { color-scheme: light dark; --fg: #1d1d1f; --bg: #ffffff; --muted: #5f6368; --rule: #d8dadd;
        --code: #f3f4f6; --link: #2f6f3e; --side: #f7f8f9; --todo: #fff4ce; }
@media (prefers-color-scheme: dark) {
  :root { --fg: #e6e6e6; --bg: #1b1c1e; --muted: #a0a4a8; --rule: #3a3c40; --code: #26282b;
          --link: #8cc56a; --side: #222326; --todo: #3d3420; }
}
* { box-sizing: border-box; }
html { scroll-padding-top: 1rem; }
body { margin: 0; color: var(--fg); background: var(--bg);
       font: 16px/1.55 "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif; }
nav { position: fixed; top: 0; bottom: 0; left: 0; width: 17rem; overflow-y: auto; padding: 1.2rem 1rem;
      background: var(--side); border-right: 1px solid var(--rule); font-size: 14px; }
nav .title { font-weight: 600; font-size: 15px; margin-bottom: .8rem; }
nav ul { list-style: none; margin: 0; padding: 0; }
nav li { margin: .15rem 0; }
nav li.h2 { margin: .3rem 0; }
p.parts { font-size: 14px; color: var(--muted); margin-top: -.6rem; }
p.parts a { white-space: nowrap; }
nav a { color: var(--fg); text-decoration: none; }
nav a:hover { color: var(--link); text-decoration: underline; }
main { margin-left: 17rem; padding: 1.5rem 3rem 4rem; max-width: 62rem; }
h1 { font-size: 2rem; }
h2 { font-size: 1.7rem; border-bottom: 1px solid var(--rule); padding-bottom: .3rem; margin-top: 2.5rem; }
h3 { font-size: 1.3rem; margin-top: 2rem; }
h4 { font-size: 1.08rem; margin-top: 1.6rem; }
h5 { font-size: 1rem; margin-top: 1.4rem; }
a { color: var(--link); }
code { background: var(--code); padding: .08rem .3rem; border-radius: 4px; font-size: .9em;
       font-family: "Cascadia Mono", Consolas, ui-monospace, monospace; }
pre { background: var(--code); padding: .8rem 1rem; overflow-x: auto; border-radius: 6px; }
pre code { padding: 0; background: none; }
table { border-collapse: collapse; margin: 1rem 0; font-size: 15px; display: block; overflow-x: auto; }
th, td { border: 1px solid var(--rule); padding: .35rem .6rem; vertical-align: top; text-align: left; }
th { background: var(--side); }
img { max-width: 100%; height: auto; border: 1px solid var(--rule); border-radius: 4px; }
p > em:only-child { color: var(--muted); }
blockquote { margin: 1rem 0; padding: .5rem 1rem; background: var(--todo); border-radius: 6px; }
blockquote p { margin: .2rem 0; }
math[display="block"] { margin: 1rem 0; overflow-x: auto; font-size: 1.1em; }
math { font-family: "Cambria Math", "STIX Two Math", "Latin Modern Math", math; }
@media (max-width: 60rem) { nav { position: static; width: auto; border-right: 0; }
                            main { margin-left: 0; padding: 1rem; } }
@media print { nav { display: none; } main { margin: 0; max-width: none; } }
"""


class GuideError(ValueError):
    """The source has a link without a target, an anchor twice or a link to another file."""


def _math(content: str, options: dict) -> str:
    display = "block" if options.get("display_mode") else "inline"
    return latex2mathml.converter.convert(content.strip(), display=display)


def anchors(markdown: str) -> list[str]:
    """Every explicit anchor of the source, in order (duplicates included)."""
    return ANCHOR.findall(markdown)


def contents(markdown: str) -> list[tuple[int, str, str]]:
    """(level, anchor, heading text) of every heading with an explicit anchor right before it."""
    return [(len(hashes), anchor, re.sub(r"[*`]", "", text).strip()) for anchor, hashes, text in ANCHOR_BEFORE_HEADING.findall(markdown)]


def with_parts_lines(markdown: str) -> str:
    """`markdown` with a line of links to the six parts right after the heading of every chapter
    that has all six (the chapter of a tab)."""
    present = set(anchors(markdown))

    def add(match: re.Match) -> str:
        chapter = match.group(2)
        if not all(f"{chapter}-{key}" in present for key, _ in PARTS):
            return match.group(1)
        links = " · ".join(f'<a href="#{chapter}-{key}">{title}</a>' for key, title in PARTS)
        return f'{match.group(1)}\n<p class="parts">{links}</p>\n'

    return CHAPTER_HEADING.sub(add, markdown)


def render(markdown: str) -> str:
    """The page of `markdown`; raises `GuideError` for what would be broken in it."""
    seen: set[str] = set()
    twice = sorted({a for a in anchors(markdown) if a in seen or seen.add(a)})
    if twice:
        raise GuideError(f"anchors given more than once: {', '.join(twice)}")
    md = MarkdownIt("commonmark", {"html": True, "typographer": False}).enable("table")
    md.use(dollarmath_plugin, allow_space=True, allow_digits=False, double_inline=True, renderer=_math)
    body = md.render(with_parts_lines(markdown)).replace(IMAGE_DIR, 'src="img/')
    missing = sorted(set(INTERNAL_LINK.findall(body)) - seen)
    if missing:
        raise GuideError(f"links without a target: {', '.join(missing)}")
    absent = sorted({path for path, _ in REPOSITORY_LINK.findall(body) if ".." in path.split("/") or not (ROOT / path).exists()})
    if absent:
        raise GuideError(f"links to files the repository does not have: {', '.join(absent)}")
    body = REPOSITORY_LINK.sub(lambda m: f'href="{REPOSITORY_FILES_URL}{m.group(1)}{m.group(2)}"', body)
    files = sorted(set(FILE_LINK.findall(body)))
    if files:
        raise GuideError(f"links to other files (the page is read on its own): {', '.join(files)}")
    nav = "\n".join(
        f'<li class="h{level}"><a href="#{anchor}">{html.escape(text)}</a></li>'
        for level, anchor, text in contents(markdown)
        if level <= 2
    )
    return (
        "<!DOCTYPE html>\n<html lang=\"en-US\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "<meta name=\"generator\" content=\"packaging/build_user_guide.py from docs/user_guide.md\">\n"
        "<title>LIME user guide</title>\n"
        f"<style>{CSS}</style>\n</head>\n<body>\n"
        f"<nav><div class=\"title\"><a href=\"#about\">LIME user guide</a></div><ul>\n{nav}\n</ul></nav>\n"
        f"<main>\n{body}</main>\n</body>\n</html>\n"
    )


def build(source: Path = SOURCE) -> str:
    return render(source.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="only check that the page is current")
    args = parser.parse_args(argv)
    try:
        page = build()
    except GuideError as error:
        print(f"docs/user_guide.md: {error}", file=sys.stderr)
        return 1
    if args.check:
        current = PAGE.read_text(encoding="utf-8") if PAGE.exists() else ""
        if current != page:
            print(f"{PAGE.relative_to(ROOT)} is not current; run: {COMMAND}", file=sys.stderr)
            return 1
        print(f"{PAGE.relative_to(ROOT)} is current")
        return 0
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(page, encoding="utf-8", newline="\n")
    print(f"{PAGE.relative_to(ROOT)} ({len(page.encode('utf-8')) // 1024} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
