"""The code on the tutorial pages runs.

Each page in docs/source/tutorials/ is a script: its fenced ``python`` blocks run in
order, in one namespace, as a reader would paste them. Blocks written as
``{code-block} python`` are excerpts shown for reading and are not run, and
``{literalinclude}`` shows files whose own tests cover them.

Trailing comments in a block line up in one column, and so do those in each
definition of the example modules the pages include. Code lines fit in 80 characters,
the width a code block on the site shows without scrolling.
"""

from __future__ import annotations

import ast
import builtins
import io
import re
import sys
import tokenize
from pathlib import Path

import pytest

TUTORIALS = Path(__file__).resolve().parents[1] / "docs" / "source" / "tutorials"
FENCE = re.compile(r"^(`{3,}|~{3,})python[ \t]*\n(.*?)^\1[ \t]*$", re.M | re.S)
PAGES = sorted(p for p in TUTORIALS.glob("*.md") if p.name != "index.md")


def script(page: Path) -> str:
    """The page's python blocks, each line at its line number on the page (the other
    lines blank), so a traceback names the page and the line."""
    text = page.read_text()
    lines = [""] * (text.count("\n") + 1)
    for m in FENCE.finditer(text):
        first = text.count("\n", 0, m.start(2))
        for k, line in enumerate(m.group(2).splitlines()):
            lines[first + k] = line
    return "\n".join(lines)


def test_every_tutorial_page_has_code():
    assert PAGES
    for page in PAGES:
        assert script(page).strip(), f"{page.name} has no python block"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_tutorial_runs(page, tmp_path, monkeypatch, fresh_kernel_caches):
    """The page runs, and a one-line ``print(...)`` with a trailing comment prints
    what the comment says."""
    monkeypatch.chdir(tmp_path)  # a page that writes files writes them here
    source = script(page)
    printed: dict = {}

    def record(*args, sep=" ", end="\n", **kwargs):
        caller = sys._getframe(1)
        if caller.f_code.co_filename == str(page):
            printed.setdefault(caller.f_lineno, []).append(sep.join(map(str, args)))
        builtins.print(*args, sep=sep, end=end, **kwargs)

    exec(compile(source, str(page), "exec"), {"__name__": "__main__", "print": record})
    lines = source.splitlines()
    for number, comment in _trailing_comments(source).items():
        if not re.match(r"\s*print\(.*\)\s*#", lines[number - 1]):
            continue
        expected = comment.lstrip("#").strip()
        got = printed.get(number)
        assert got, f"{page.name}:{number}: the print did not run"
        assert got == [
            expected
        ], f"{page.name}:{number}: printed {got}, the page says {expected!r}"


def _trailing_comments(code: str) -> dict:
    """The text of each comment that follows code on its line, by line number."""
    return {line: text for line, (_, text) in _trailing_comment_tokens(code).items()}


def _trailing_comment_columns(code: str) -> dict:
    """The column of each comment that follows code on its line."""
    return {line: col for line, (col, _) in _trailing_comment_tokens(code).items()}


def _trailing_comment_tokens(code: str) -> dict:
    skip = (
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENCODING,
        tokenize.ENDMARKER,
    )
    tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    with_code = {t.start[0] for t in tokens if t.type not in skip}
    return {
        t.start[0]: (t.start[1], t.string)
        for t in tokens
        if t.type == tokenize.COMMENT and t.start[0] in with_code
    }


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_trailing_comments_line_up_on_the_page(page):
    text = page.read_text()
    for m in FENCE.finditer(text):
        columns = set(_trailing_comment_columns(m.group(2)).values())
        line = text.count("\n", 0, m.start()) + 1
        assert len(columns) <= 1, f"{page.name}:{line}: comments at columns {columns}"


def test_trailing_comments_line_up_in_included_examples():
    # The tutorials include definitions from these files, so each definition follows
    # the pages' rule. black puts two spaces before an inline comment, so a definition
    # whose comments would need different padding puts them on their own lines.
    for path in sorted((TUTORIALS.parents[2] / "examples").glob("*/*.py")):
        source = path.read_text()
        lines = source.splitlines()
        for node in ast.parse(source).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                first = node.lineno - 1 - len(node.decorator_list)
                code = "\n".join(lines[first : node.end_lineno]) + "\n"
                columns = set(_trailing_comment_columns(code).values())
                assert len(columns) <= 1, f"{path}: {node.name}: columns {columns}"


CODE = re.compile(r"^(`{3,})(?:python|bash|shell)[ \t]*\n(.*?)^\1[ \t]*$", re.M | re.S)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_code_lines_fit_the_code_block(page):
    text = page.read_text()
    for m in CODE.finditer(text):
        first = text.count("\n", 0, m.start(2)) + 1
        for k, line in enumerate(m.group(2).splitlines()):
            assert len(line) <= 80, f"{page.name}:{first + k}: {len(line)} characters"
