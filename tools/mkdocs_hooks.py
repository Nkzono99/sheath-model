"""MkDocs hooks that render the GitHub-flavoured documentation as the project site.

``docs/`` and ``README.md`` are written for GitHub: inline math is ``$`...`$``, display math is a
``math`` fence, notes are GitHub alerts (``> [!NOTE]``) and source files are linked relative to
the repository. The hooks rewrite these for MkDocs Material without changing the sources:

- the home page is ``README.md``, with ``docs/`` links pointing into the site;
- math becomes ``\\(...\\)`` and ``$$`` blocks for ``pymdownx.arithmatex``;
- GitHub alerts become admonitions;
- links to files outside ``docs/`` point to the repository on GitHub.
"""

from __future__ import annotations

import posixpath
import re
from pathlib import Path

from mkdocs.structure.files import File

BRANCH = "main"
ALERTS = {
    "NOTE": ("note", "注記"),
    "TIP": ("tip", "ヒント"),
    "IMPORTANT": ("info", "重要"),
    "WARNING": ("warning", "注意"),
    "CAUTION": ("danger", "警告"),
}
FENCE = re.compile(r"^(?P<indent>\s*)(?P<fence>`{3,}|~{3,})(?P<info>.*)$")
ALERT = re.compile(r"^>\s*\[!(?P<kind>[A-Z]+)\]\s*$")
INLINE_MATH = re.compile(r"\$`(.+?)`\$")
LINK = re.compile(r"(?P<head>\]\()(?P<target>[^)\s]+)(?P<tail>\))")
EXTERNAL = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|#|/)", re.IGNORECASE)
HOME_WIDGET = '<div class="sm-widget" data-widget="steady-populations"></div>\n'


def on_files(files, config):
    readme = Path(config["config_file_path"]).parent / "README.md"
    files.append(File.generated(config, "index.md", content=readme.read_text(encoding="utf-8")))
    return files


def on_page_markdown(markdown, page, config, files):
    repository = config["repo_url"].rstrip("/")
    if page.file.src_uri == "index.md":
        page.edit_url = f"{repository}/edit/{BRANCH}/README.md"
        markdown = _rewrite_links(markdown, repository, base="")
        # The home page shows the particle view of the inner layers next to the figure of their potential.
        markdown, placed = re.subn(r"^(.*figures/steady_layer_types\.png.*)$", r'\1\n\n' + HOME_WIDGET, markdown,
                                   count=1, flags=re.MULTILINE)
        if not placed:
            raise ValueError("README.md has no steady_layer_types.png line to place the home widget after")
    else:
        markdown = _rewrite_links(markdown, repository, base=posixpath.join("docs", posixpath.dirname(page.file.src_uri)))
    return _render_github_syntax(markdown)


def _rewrite_links(markdown, repository, base):
    """Point docs/ links into the site and other repository files to GitHub."""

    def replace(match):
        target = match["target"]
        if EXTERNAL.match(target):
            return match[0]
        path, anchor = (target.split("#", 1) + [""])[:2]
        resolved = posixpath.normpath(posixpath.join(base, path)) if path else ""
        if not path or resolved == "docs" or resolved.startswith("docs/"):
            if base == "":
                target = posixpath.relpath(resolved, "docs") + (f"#{anchor}" if anchor else "")
            return f"{match['head']}{target}{match['tail']}"
        kind = "tree" if path.endswith("/") else "blob"
        url = f"{repository}/{kind}/{BRANCH}/{resolved}" + (f"#{anchor}" if anchor else "")
        return f"{match['head']}{url}{match['tail']}"

    return _outside_code(markdown, lambda line: LINK.sub(replace, line))


def _outside_code(markdown, transform):
    lines, fence = [], None
    for line in markdown.split("\n"):
        match = FENCE.match(line)
        if fence is None and match:
            fence = match["fence"]
        elif fence is not None and match and match["fence"].startswith(fence[0]) and len(match["fence"]) >= len(fence) \
                and not match["info"].strip():
            fence = None
        elif fence is None:
            line = transform(line)
        lines.append(line)
    return "\n".join(lines)


def _render_github_syntax(markdown):
    out, fence, math, alert = [], None, False, None
    source = markdown.split("\n")
    i = 0
    while i < len(source):
        line = source[i]
        match = FENCE.match(line)
        if fence is not None:
            if match and match["fence"].startswith(fence[0]) and len(match["fence"]) >= len(fence) \
                    and not match["info"].strip():
                fence = None
                if math:
                    line, math = f"{match['indent']}$$", False
            out.append(line)
            i += 1
            continue
        if match:
            fence = match["fence"]
            if match["info"].strip() == "math":
                line, math = f"{match['indent']}$$", True
            out.append(line)
            i += 1
            continue
        alert = ALERT.match(line)
        if alert and alert["kind"] in ALERTS:
            body = []
            i += 1
            while i < len(source) and source[i].startswith(">"):
                body.append(re.sub(r"^> ?", "", source[i]))
                i += 1
            out.extend(_admonition(alert["kind"], body))
            continue
        out.append(INLINE_MATH.sub(r"\\(\1\\)", line))
        i += 1
    return "\n".join(out)


def _admonition(kind, body):
    style, title = ALERTS[kind]
    if body and body[0].startswith("**") and (body[0].endswith("  ") or body[0].endswith("\\")):
        title = body.pop(0).rstrip(" \\").replace("**", "").strip()
    title = INLINE_MATH.sub(r"\\(\1\\)", title).replace('"', "”")
    rendered = _render_github_syntax("\n".join(body)).split("\n")
    return [f'!!! {style} "{title}"', ""] + [f"    {line}" if line.strip() else "" for line in rendered] + [""]
