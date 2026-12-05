"""Point README.md's relative links and images at one revision of the GitHub repository.

PyPI shows README.md as the project's description but resolves no relative path, so a
link such as ``docs/source/api/index.md`` or an image such as ``docs/assets/...svg``
breaks there. The release workflow runs this on its own checkout, before it builds the
distributions, with the tag it releases: links then open that revision's files on
GitHub and images load from ``raw.githubusercontent.com``. The README in the repository
keeps its relative paths, which GitHub resolves.

usage: python scripts/pypi_readme.py <git ref> [path to README.md]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPOSITORY = "https://github.com/bobbyyyan/scorch"
RAW = "https://raw.githubusercontent.com/bobbyyyan/scorch"

# A target that is already absolute: a URL with a scheme, a fragment, or a site path.
_ABSOLUTE = re.compile(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*:|#|/)")
# Markdown's "](target" or "](target title": the target of a link or an image.
_MARKDOWN_TARGET = re.compile(r"\]\((?P<target>[^)\s]+)")
# HTML attributes: src and srcset name images, href links.
_HTML = re.compile(r"\b(?P<attribute>src|srcset|href)=\"(?P<value>[^\"]*)\"")


def absolute(target: str, ref: str, image: bool) -> str:
    """``target`` as a URL into the repository at ``ref``; absolute targets unchanged."""

    if not target or _ABSOLUTE.match(target):
        return target
    if target.startswith("./"):
        target = target[2:]
    return f"{RAW}/{ref}/{target}" if image else f"{REPOSITORY}/blob/{ref}/{target}"


def rewrite(text: str, ref: str) -> str:
    """``text`` with every relative Markdown or HTML link and image made absolute."""

    def is_image(position: int) -> bool:
        """Whether the "]" at ``position`` closes an image: its "[" follows a "!".
        The text may hold brackets of its own, as a badge's link holds its image."""

        depth = 0
        for index in range(position, -1, -1):
            if text[index] == "]":
                depth += 1
            elif text[index] == "[":
                depth -= 1
                if depth == 0:
                    return index > 0 and text[index - 1] == "!"
        return False

    def markdown(match: "re.Match[str]") -> str:
        target = absolute(match["target"], ref, image=is_image(match.start()))
        return f"]({target}"

    def html(match: "re.Match[str]") -> str:
        attribute, value = match["attribute"], match["value"]
        if attribute == "srcset":  # comma-separated "url [descriptor]" candidates
            candidates = []
            for candidate in value.split(","):
                parts = candidate.strip().split(None, 1)
                if parts:
                    parts[0] = absolute(parts[0], ref, image=True)
                candidates.append(" ".join(parts))
            value = ", ".join(candidates)
        else:
            value = absolute(value, ref, image=attribute == "src")
        return f'{attribute}="{value}"'

    return _HTML.sub(html, _MARKDOWN_TARGET.sub(markdown, text))


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    ref = argv[1]
    path = Path(argv[2] if len(argv) == 3 else "README.md")
    text = path.read_text(encoding="utf-8")
    path.write_text(rewrite(text, ref), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
