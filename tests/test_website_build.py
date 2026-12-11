"""The site build's ``literalinclude`` and redirects (website/build.py).

The documentation pages include code from ``examples/`` by text markers, so a change
to an example can break a page; these tests find that before the site is built. They
need the site's packages (website/requirements.txt) and skip without them.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

pytest.importorskip("markdown_it")
pytest.importorskip("mdit_py_plugins")
pytest.importorskip("pygments")

REPO = Path(__file__).resolve().parents[1]
INCLUDE = re.compile(
    r"^(`{3,})\{literalinclude\}[ \t]+(\S+)[ \t]*\n((?::[\w-]+:.*\n)*)\1[ \t]*$", re.M
)


@pytest.fixture(scope="module")
def build():
    spec = importlib.util.spec_from_file_location(
        "scorch_website_build", REPO / "website" / "build.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def site(build, tmp_path, monkeypatch):
    """The build pointed at a repository in ``tmp_path`` with one source file,
    ``examples/m.py``, and a page ``tutorials/page``."""
    docs = tmp_path / "docs" / "source"
    (docs / "tutorials").mkdir(parents=True)
    (tmp_path / "examples").mkdir()
    (tmp_path / "examples" / "m.py").write_text(
        "import torch\n"
        "\n"
        "class Layer:\n"
        "    def forward(self, x):\n"
        "        return x\n"
        "\n"
        "    def backward(self, g):\n"
        "        return g\n"
    )
    monkeypatch.setattr(build, "REPO", tmp_path)
    monkeypatch.setattr(build, "DOCS", docs)
    monkeypatch.setattr(build, "OUT", tmp_path / "dist")
    return build


def include(build, opts, arg="../../../examples/m.py"):
    code, _ = build.Renderer("tutorials/page", {}).literalinclude(arg, opts)
    return code


def test_markers(site):
    assert include(site, {"start-at": "class Layer", "end-before": "def backward"}) == (
        "class Layer:\n    def forward(self, x):\n        return x\n\n"
    )
    assert include(site, {"start-after": "class Layer", "end-at": "return x"}) == (
        "    def forward(self, x):\n        return x\n"
    )


def test_end_at_searches_after_the_start_at_line(site):
    # Sphinx looks for end-at after the line start-at kept, even when that line
    # contains the end marker too.
    assert include(site, {"start-at": "def ", "end-at": "def "}) == (
        "    def forward(self, x):\n        return x\n\n    def backward(self, g):\n"
    )


def test_lines_then_dedent(site):
    opts = {"start-at": "def backward", "lines": "1-2", "dedent": ""}
    assert include(site, opts) == "def backward(self, g):\n    return g\n"
    opts = {"start-at": "def backward", "dedent": "4"}
    assert include(site, opts) == "def backward(self, g):\n    return g\n"


@pytest.mark.parametrize(
    "opts",
    [
        {"start-at": "class Missing"},
        {"end-before": "class Missing"},
        {"start-after": "class", "start-at": "class"},
        {"lines": "20-30"},
        {"start-at": "class Layer", "dedent": "2"},
        {"pyobject": "Layer"},
    ],
    ids=["start", "end", "both-starts", "lines", "dedent-code", "unknown-option"],
)
def test_bad_include_stops_the_build(site, opts):
    with pytest.raises(SystemExit):
        include(site, opts)


def test_file_outside_the_repository_stops_the_build(site, tmp_path):
    (tmp_path.parent / "outside.py").write_text("x = 1\n")
    with pytest.raises(SystemExit):
        include(site, {}, arg="../../../../outside.py")


def test_redirects(site, monkeypatch, tmp_path):
    (site.DOCS / "tutorials" / "new.md").write_text("# New\n")
    (tmp_path / "dist").mkdir()
    monkeypatch.setattr(site, "REDIRECTS", {"tutorials/old": "tutorials/new"})
    site.write_redirects()
    assert (tmp_path / "dist" / "_redirects").read_text().splitlines() == [
        f"/{site.page_url('tutorials/old')} /{site.page_url('tutorials/new')} 301",
        f"/docs/tutorials/old.html /{site.page_url('tutorials/new')} 301",
    ]
    monkeypatch.setattr(site, "REDIRECTS", {"tutorials/old": "tutorials/missing"})
    with pytest.raises(SystemExit):
        site.write_redirects()
    (site.DOCS / "tutorials" / "old.md").write_text("# Old\n")
    monkeypatch.setattr(site, "REDIRECTS", {"tutorials/old": "tutorials/new"})
    with pytest.raises(SystemExit):
        site.write_redirects()


def test_every_redirect_leads_from_a_removed_page_to_a_page(build):
    for old, new in build.REDIRECTS.items():
        assert not (build.DOCS / f"{old}.md").exists(), old
        assert (build.DOCS / f"{new}.md").exists(), new


def test_every_include_in_the_docs_resolves(build):
    found = 0
    for page in sorted(build.DOCS.rglob("*.md")):
        docname = str(page.relative_to(build.DOCS).with_suffix(""))
        for m in INCLUDE.finditer(page.read_text()):
            opts = dict(
                re.match(r":([\w-]+):\s*(.*)$", line).groups()
                for line in m.group(3).splitlines()
            )
            code, _ = build.Renderer(docname, {}).literalinclude(m.group(2), opts)
            assert code.strip(), f"{docname}: {m.group(2)}"
            found += 1
    assert found, "no literalinclude found in docs/source"


CODE_BLOCK = '<div class="code hl"><pre>x = 1</pre></div>'


@pytest.mark.parametrize(
    "path, body, paned",
    [
        ("tutorials/page", f"<p>Build it:</p>{CODE_BLOCK}", True),
        ("tutorials/index", "<p>Each tutorial is one script.</p>", False),
        ("user_guide/page", f"<p>Build it:</p>{CODE_BLOCK}", False),
    ],
)
def test_only_tutorials_with_code_get_the_code_pane(site, path, body, paned):
    """docs.js moves the code of a page whose article has data-panes into a pane
    beside the text on a wide screen: tutorials only, and only when they have code."""
    page = site.DOCS / f"{path}.md"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text("# Page\n\nBuild it.\n")
    html = site.docs_page(path, "Page", body, [], [], [], "../../", False, False, [])
    article = re.search(r"<article\b[^>]*>", html).group(0)
    assert ("data-panes" in article) == paned
