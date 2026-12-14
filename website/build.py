"""Build the Scorch website into website/dist/.

    python website/build.py

Inputs: website/src/ (landing page, CSS, JS, images, fonts), docs/source/ (the
documentation, MyST Markdown), the docstrings of the objects that docs/source/api/*.md
documents (read by website/api.py, which imports scorch from src/), and KaTeX and
mermaid from website/node_modules (`npm ci` in website/).
"""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import sys
import textwrap
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.token import Token
from mdit_py_plugins.colon_fence import colon_fence_plugin
from mdit_py_plugins.deflist import deflist_plugin
from mdit_py_plugins.dollarmath import dollarmath_plugin
from mdit_py_plugins.front_matter import front_matter_plugin
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.token import STANDARD_TYPES, Comment, Name, Operator, Punctuation
from pygments.util import ClassNotFound

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SRC = HERE / "src"
OUT = HERE / "dist"
DOCS = REPO / "docs" / "source"
NODE = HERE / "node_modules"
API: dict = {}
REPO_URL = "https://github.com/bobbyyyan/scorch"
PAPER_DOI = "https://doi.org/10.1109/CGO68049.2026.11394842"
# The address the site is served at, for canonical links, social previews and the
# sitemap (for example https://scorch.example.org). Empty: those are left out.
SITE_URL = os.environ.get("SITE_URL", "").rstrip("/")

esc = html.escape
CUR = ' aria-current="page"'


# ---------------------------------------------------------------------------
# Shared page chrome
# ---------------------------------------------------------------------------

INIT_JS = (
    "(function(){var d=document.documentElement,t=null;"
    "try{t=localStorage.getItem('scorch-theme')}catch(e){}"
    "if(t!=='dark'&&t!=='light')t=matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light';"
    "d.dataset.theme=t;})();"
)


def page_url(docname: str) -> str:
    """The URL path Cloudflare serves a docs page at, without the leading slash."""
    if docname == "index":
        return "docs/"
    if docname.endswith("/index"):
        return "docs/" + docname[: -len("index")]
    return "docs/" + docname


def head(root: str, url: str | None = None, title: str = "Scorch",
         description: str = "A sparse tensor compiler for PyTorch", meta_description: bool = False) -> str:
    """Shared <head> content. ``url`` is the page's path below the site root, or None
    for a page without a canonical address (the 404 page). ``title`` and
    ``description`` are what link previews show; ``meta_description`` also writes the
    description as the page's ``<meta name="description">`` (the landing page writes
    its own)."""
    image = f"{SITE_URL}/assets/img/social-preview.png" if SITE_URL else f"{root}assets/img/social-preview.png"
    meta = f'\n<meta name="description" content="{esc(description)}">' if meta_description else ""
    canonical = ""
    if SITE_URL and url is not None:
        canonical = f'\n<link rel="canonical" href="{SITE_URL}/{url}">\n<meta property="og:url" content="{SITE_URL}/{url}">'
    return f"""<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<script>{INIT_JS}</script>
<meta name="theme-color" content="#f3f3f0" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#000000" media="(prefers-color-scheme: dark)">
<link rel="icon" href="{root}assets/img/favicon.svg" type="image/svg+xml">
<link rel="icon" href="{root}assets/img/favicon.ico" sizes="any">
<link rel="apple-touch-icon" href="{root}assets/img/apple-touch-icon.png">
<link rel="preload" href="{root}assets/fonts/InstrumentSans.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="{root}assets/css/site.css">
<meta property="og:type" content="website">
<meta property="og:site_name" content="Scorch">
<meta property="og:title" content="{esc(title)}">
<meta property="og:description" content="{esc(description)}">
<meta property="og:image" content="{image}">
<meta name="twitter:card" content="summary_large_image">{meta}{canonical}"""


ICON_SEARCH = '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><circle cx="8.5" cy="8.5" r="5.5"/><path d="m13 13 4 4"/></svg>'
ICON_SUN = '<svg class="sun" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><circle cx="10" cy="10" r="3.6"/><path d="M10 1.8v2M10 16.2v2M1.8 10h2M16.2 10h2M4.2 4.2l1.4 1.4M14.4 14.4l1.4 1.4M4.2 15.8l1.4-1.4M14.4 5.6l1.4-1.4"/></svg>'
ICON_MOON = '<svg class="moon" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="M16.5 12.4A7 7 0 0 1 7.6 3.5a7 7 0 1 0 8.9 8.9Z"/></svg>'
ICON_GH = '<svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>'
ICON_MENU = '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M3 6h14M3 10h14M3 14h14"/></svg>'

NAV_LINKS = [
    ("Get started", "docs/getting_started/index.html", "getting_started"),
    ("Guide", "docs/user_guide/index.html", "user_guide"),
    ("Tutorials", "docs/tutorials/index.html", "tutorials"),
    ("Compiler", "docs/compiler/index.html", "compiler"),
    ("API", "docs/api/index.html", "api"),
]


def nav(root: str, current: str = "") -> str:
    links = "".join(
        f'<li><a href="{root}{href}"{CUR if key and current.startswith(key) else ""}>{label}</a></li>'
        for label, href, key in NAV_LINKS
    )
    links += f'<li><a href="{PAPER_DOI}">Paper</a></li>'
    return f"""<a class="skip-link" href="#main">Skip to content</a>
<header class="nav">
  <div class="nav-inner">
    <a class="brand" href="{root}index.html" aria-label="Scorch home">
      <img class="brand-light" src="{root}assets/img/scorch-horizontal.svg" alt="Scorch" height="26">
      <img class="brand-dark" src="{root}assets/img/scorch-horizontal-dark.svg" alt="Scorch" height="26">
    </a>
    <ul class="nav-links">{links}</ul>
    <span class="nav-spacer"></span>
    <div class="nav-actions">
      <button class="search-trigger" type="button" data-search-open aria-label="Search the documentation">{ICON_SEARCH}<span class="label">Search</span><span class="kbd">⌘K</span></button>
      <button class="icon-btn theme-toggle" type="button" aria-label="Switch between light and dark theme">{ICON_SUN}{ICON_MOON}</button>
      <a class="icon-btn" href="{REPO_URL}" aria-label="Scorch on GitHub">{ICON_GH}</a>
      <button class="icon-btn nav-menu-btn" type="button" aria-expanded="false" aria-label="Menu">{ICON_MENU}</button>
    </div>
  </div>
</header>"""


def footer(root: str) -> str:
    return f"""<footer class="footer">
  <div class="footer-inner">
    <div>
      <img class="brand-light" src="{root}assets/img/scorch-horizontal.svg" alt="Scorch" height="26">
      <img class="brand-dark" src="{root}assets/img/scorch-horizontal-dark.svg" alt="Scorch" height="26">
      <p class="fine">A sparse tensor compiler for PyTorch. Research software, released under the MIT License.</p>
    </div>
    <div><h2>Documentation</h2><ul>
      <li><a href="{root}docs/getting_started/index.html">Get started</a></li>
      <li><a href="{root}docs/user_guide/index.html">User guide</a></li>
      <li><a href="{root}docs/compiler/index.html">Compiler</a></li>
      <li><a href="{root}docs/api/index.html">API reference</a></li></ul></div>
    <div><h2>Project</h2><ul>
      <li><a href="{REPO_URL}">GitHub</a></li>
      <li><a href="{REPO_URL}/issues">Issues</a></li>
      <li><a href="{root}docs/changelog.html">Changelog</a></li>
      <li><a href="{REPO_URL}/blob/main/LICENSE">License</a></li></ul></div>
    <div><h2>Paper</h2><ul>
      <li><a href="{PAPER_DOI}">CGO 2026 (DOI)</a></li>
      <li><a href="https://fredrikbk.com/publications/scorch.pdf">PDF</a></li>
      <li><a href="{root}docs/citation.html">Citation</a></li></ul></div>
  </div>
</footer>"""


SEARCH_DIALOG = f"""<dialog class="search-dialog" id="search" aria-label="Search the documentation">
  <div class="search-head">{ICON_SEARCH}<input type="search" placeholder="Search the documentation" aria-label="Search the documentation" autocomplete="off" spellcheck="false"><span class="kbd">esc</span></div>
  <ul class="search-results" role="listbox"></ul>
  <div class="search-foot"><span>↑ ↓ move</span><span>↵ open</span><span>esc close</span></div>
</dialog>"""


# ---------------------------------------------------------------------------
# Highlighting
# ---------------------------------------------------------------------------

FMT = HtmlFormatter(nowrap=True)
LANG_ALIAS = {"": "text", "shell": "bash", "sh": "bash", "console": "console", "py": "python", "python3": "python",
              "pycon": "pycon", "c++": "cpp", "cxx": "cpp", "text": "text", "none": "text", "toml": "toml",
              "yaml": "yaml", "json": "json", "ini": "ini", "bibtex": "bibtex", "bib": "bibtex", "default": "python",
              "ipython": "python", "rst": "rst", "make": "make", "diff": "diff"}


def lexer_for(code: str, lang: str):
    lang = (lang or "").strip().lower()
    lang = LANG_ALIAS.get(lang, lang)
    if lang in ("python", "text") and code.lstrip().startswith(">>>"):
        lang = "pycon"
    try:
        return get_lexer_by_name(lang)
    except ClassNotFound:
        return get_lexer_by_name("text")


def hl(code: str, lang: str) -> str:
    return highlight(code, lexer_for(code, lang), FMT)


# ---------------------------------------------------------------------------
# Code blocks: one span per line, so a narrow screen can wrap each line under its own
# indentation, and each trailing comment in a span of its own beside a numbered marker,
# so a narrow screen can show the markers with the comments listed under the block
# (callouts) while a wide one shows the comments aligned at the end of their lines.
# ---------------------------------------------------------------------------

def _token_class(ttype) -> str:
    while ttype not in STANDARD_TYPES:
        ttype = ttype.parent
    return STANDARD_TYPES[ttype]


def _is_trailing_comment(ttype) -> bool:
    return ttype in Comment and ttype not in Comment.Preproc and ttype not in Comment.Hashbang


def _comment_text(value: str) -> str:
    """A comment's words without its delimiters: ``# CSR`` -> ``CSR``."""
    s = value.strip()
    for opening, closing in (("#", ""), ("//", ""), ("/*", "*/")):
        if s.startswith(opening) and s.endswith(closing):
            return s[len(opening):len(s) - len(closing)].strip()
    return s


def _span(ttype, text: str, breaks: set[int], offset: int) -> str:
    """``text`` (a token at column ``offset``) as HTML, with <wbr> at the columns in
    ``breaks``: a wrapped line may break there."""
    out, last = [], 0
    for k in range(len(text)):
        if offset + k in breaks:
            out.append(esc(text[last:k], quote=False) + "<wbr>")
            last = k
    out.append(esc(text[last:], quote=False))
    body = "".join(out)
    cls = _token_class(ttype)
    return f'<span class="{cls}">{body}</span>' if cls else body


def _break_columns(toks) -> set[int]:
    """Columns before which a wrapped code line may break: after an opening bracket or a
    comma, and before an attribute's dot, but never before a closing bracket."""
    line = "".join(v for _, v in toks)
    breakable, col = set(), 0
    for ttype, value in toks:
        if ttype in Punctuation or ttype in Operator or ttype in Name:
            breakable.update(range(col, col + len(value)))
        col += len(value)
    cols = set()
    for k, ch in enumerate(line):
        if k not in breakable:
            continue
        nxt = line[k + 1] if k + 1 < len(line) else ""
        if ch in "([," and nxt and nxt not in ")],":
            cols.add(k + 1)
        elif ch == "." and k > 0 and (line[k - 1].isalnum() or line[k - 1] in "_)]"):
            cols.add(k)
    return cols


def _indent(raw: str) -> int:
    """The column a line's code starts in: after a console prompt and the spaces after it."""
    body = raw[4:] if raw.startswith((">>> ", "... ")) else raw
    return len(raw) - len(body) + len(body) - len(body.lstrip(" "))


def code_pre(code: str, lang: str) -> str:
    """``code`` highlighted as a <pre> of line spans, followed by the list of its
    trailing comments (an <ol class="callouts">) when it has any."""
    code = code.rstrip("\n") + "\n"
    lines = [[]]
    for ttype, value in lexer_for(code, lang).get_tokens(code):
        for k, part in enumerate(value.split("\n")):
            if k:
                lines.append([])
            if part:
                lines[-1].append((ttype, part))
    while lines and not lines[-1]:
        lines.pop()
    out, notes = [], []
    for toks in lines:
        last = len(toks) - 1
        while last >= 0 and not toks[last][1].strip():
            last -= 1
        start = None
        if last > 0 and _is_trailing_comment(toks[last][0]) and any(v.strip() for _, v in toks[:last]):
            start = last
            while start > 0 and not toks[start - 1][1].strip():
                start -= 1
        code_toks = toks if start is None else toks[:start]
        breaks = _break_columns(code_toks)
        body, col = [], 0
        for n, (ttype, value) in enumerate(code_toks):
            if n == 0 and len(value) >= 8 and not value.strip(" "):
                # deep indentation in a span of its own: a narrow screen caps its width
                body.append(f'<span class="ind">{value}</span>')
            else:
                body.append(_span(ttype, value, breaks, col))
            col += len(value)
        if start is not None:
            trail = "".join(_span(t, v, set(), 0) for t, v in toks[start:])
            notes.append(_comment_text(toks[last][1]))
            body.append(f'<span class="trail">{trail}</span><span class="callout" aria-hidden="true">{len(notes)}</span>')
        hang = _indent("".join(v for _, v in toks)) + 4
        out.append(f'<span class="ln" style="--hang:{hang}ch">{"".join(body)}\n</span>')
    pre = f'<pre>{"".join(out)}</pre>'
    if notes:
        items = "".join(f'<li><span class="callout">{n}</span>{esc(t, quote=False)}</li>' for n, t in enumerate(notes, 1))
        pre += f'<ol class="callouts">{items}</ol>'
    return pre


# A BibTeX field that wraps continues under its value: the column after "= {" (or
# '= "'). Other lines continue under their own indentation.
_BIB_FIELD = re.compile(r'\s*[\w-]+\s*=\s*[{"]?')


def _hang(raw: str) -> int:
    """Characters a wrapped continuation of ``raw`` is indented by."""
    m = _BIB_FIELD.match(raw)
    return len(m.group(0)) if m else len(raw) - len(raw.lstrip())


def _keep_together(line: str, n: int) -> str:
    """``line`` (HTML) with the spaces among its first ``n`` characters of text made
    no-break, so a line breaks only inside its value."""
    out, left = [], n
    for part in re.split(r"(<[^>]+>)", line):
        if left > 0 and part and not part.startswith("<"):
            out.append(part[:left].replace(" ", "&nbsp;") + part[left:])
            left -= len(part)
        else:
            out.append(part)
    return "".join(out)


def hanging_lines(code: str, highlighted: str) -> str:
    """Wrap each line of ``highlighted`` (Pygments HTML of ``code``) in a block whose
    wrapped continuation lines hang under the line's value, so ``white-space:
    pre-wrap`` can wrap a long field without losing the alignment. A token span open
    at a line break is closed before it and reopened after it. The text up to the
    value does not break; the copy button copies the original ``code``."""
    raw_lines = code.rstrip("\n").split("\n")
    out, open_spans, k, line, pos = [], [], 0, "", 0
    for m in re.finditer(r"<span[^>]*>|</span>|\n", highlighted):
        line += highlighted[pos:m.start()]
        pos = m.end()
        tok = m.group(0)
        if tok == "\n":
            hang = _hang(raw_lines[k]) if k < len(raw_lines) else 0
            body = _keep_together(line + "</span>" * len(open_spans), hang)
            out.append(f'<span class="ln" style="--hang:{hang}ch">{body}\n</span>')
            k += 1
            line = "".join(open_spans)
        elif tok == "</span>":
            open_spans.pop()
            line += tok
        else:
            open_spans.append(tok)
            line += tok
    line += highlighted[pos:]
    if line.strip():
        out.append(f'<span class="ln" style="--hang:0ch">{line}</span>')
    return "".join(out)


def bibtex_pre(code: str) -> str:
    """A BibTeX block: wrapped lines hang under their values, and the copy button
    copies ``code`` exactly."""
    code = code.rstrip("\n") + "\n"
    return (f'<pre class="lines" data-copy="{esc(code.rstrip(chr(10)))}">'
            f"{hanging_lines(code, hl(code, 'bibtex'))}</pre>")


def code_block(code: str, lang: str) -> str:
    if LANG_ALIAS.get((lang or "").strip().lower(), (lang or "").strip().lower()) == "bibtex":
        return f'<div class="code hl">{bibtex_pre(code)}</div>'
    code = code.rstrip("\n") + "\n"
    copy = ""
    if (lang or "").lower() in ("pycon",) or code.lstrip().startswith(">>>"):
        stripped = "\n".join(l[4:] for l in code.splitlines() if l.startswith((">>> ", "... ")))
        copy = f' data-copy="{esc(stripped)}"'
    return f'<div class="code hl"{copy}>{code_pre(code, lang)}</div>'


# ---------------------------------------------------------------------------
# Docs discovery
# ---------------------------------------------------------------------------

TOCTREE_RE = re.compile(r"```\{toctree\}\n(.*?)```", re.S)


def parse_toctree(block: str):
    caption, hidden, entries = None, False, []
    for ln in block.splitlines():
        s = ln.strip()
        if not s:
            continue
        m = re.match(r":(\w+):\s*(.*)", s)
        if m:
            if m.group(1) == "caption":
                caption = m.group(2)
            if m.group(1) == "hidden":
                hidden = True
            continue
        m = re.match(r"(.*?)\s*<(.+)>$", s)
        entries.append((m.group(1), m.group(2)) if m else (None, s))
    return caption, hidden, entries


def doc_title(path: str) -> str:
    text = (DOCS / f"{path}.md").read_text()
    text = re.sub(r"^---\n.*?\n---\n", "", text, flags=re.S)
    m = re.search(r"^# (.+)$", text, re.M)
    return m.group(1).strip() if m else path


def title_text(t: str) -> str:
    return re.sub(r"`([^`]*)`", r"\1", t)


def title_html(t: str) -> str:
    return re.sub(r"`([^`]*)`", lambda m: f"<code>{esc(m.group(1))}</code>", esc(t, quote=False).replace("&#x27;", "'"))


def resolve_doc(base: str, target: str) -> str:
    target = target.strip()
    if target.startswith("/"):
        return target[1:].removesuffix(".md")
    parts = base.split("/")[:-1] + target.removesuffix(".md").split("/")
    out = []
    for p in parts:
        if p == "..":
            out.pop()
        elif p and p != ".":
            out.append(p)
    return "/".join(out)


def build_nav():
    """Sections from the root toctrees; each section is (caption, [paths])."""
    root_text = (DOCS / "index.md").read_text()
    sections = []
    for block in TOCTREE_RE.findall(root_text):
        caption, _, entries = parse_toctree(block)
        paths = []
        for _, target in entries:
            p = resolve_doc("index", target)
            paths.append(p)
            sub = DOCS / f"{p}.md"
            if sub.exists() and p.endswith("/index"):
                for b2 in TOCTREE_RE.findall(sub.read_text()):
                    _, _, e2 = parse_toctree(b2)
                    for _, t2 in e2:
                        q = resolve_doc(p, t2)
                        if q not in paths and (DOCS / f"{q}.md").exists():
                            paths.append(q)
        sections.append((caption or "", paths))
    return sections


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def slugify(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s).lower()
    s = re.sub(r"[^\w\s-]", "", s)
    return re.sub(r"[\s_]+", "-", s).strip("-") or "section"


API_PAGE = {}   # object name -> (page path, anchor)
LABELS = {}     # MyST target "(name)=" -> (page path, heading text of the element after it)
_TARGET = re.compile(r"^\(([\w.:-]+)\)=\s*$")


def collect_labels(pages):
    """Record each MyST target and the heading that follows it, as Sphinx does for
    {ref}; a target before anything other than a heading gets the page title."""
    for page in pages:
        lines = (DOCS / f"{page}.md").read_text().splitlines()
        for k, line in enumerate(lines):
            m = _TARGET.match(line)
            if not m:
                continue
            nxt = next((x for x in lines[k + 1:] if x.strip()), "")
            h = re.match(r"#+\s+(.*)", nxt)
            LABELS[m.group(1)] = (page, h.group(1).strip() if h else TITLES.get(page, page))


def _target_rule(state, start, end, silent):
    line = state.src[state.bMarks[start] + state.tShift[start]:state.eMarks[start]]
    m = _TARGET.match(line)
    if not m:
        return False
    if not silent:
        tok = state.push("myst_target", "", 0)
        tok.meta = {"label": m.group(1)}
        tok.map = [start, start + 1]
    state.line = start + 1
    return True



def api_index():
    for name, obj in API.items():
        page = obj.get("page", "api/index.md").removesuffix(".md")
        API_PAGE[name] = (page, name)
        short = name.split(".")[-1]
        API_PAGE.setdefault(f"scorch.{short}", (page, name))
        API_PAGE.setdefault(short, (page, name))
        for m in obj.get("members", []):
            full = f"{name}.{m['name']}"
            API_PAGE[full] = (page, full)
            API_PAGE.setdefault(f"scorch.{short}.{m['name']}", (page, full))
            API_PAGE.setdefault(f"{short}.{m['name']}", (page, full))


def rel(from_page: str, to_page: str, anchor: str = "") -> str:
    depth = from_page.count("/")
    return "../" * depth + f"{to_page}.html" + (f"#{anchor}" if anchor else "")


class Renderer:
    def __init__(self, page: str, titles: dict):
        self.page = page
        self.titles = titles
        self.headings = []      # (level, id, text)
        self.ids = set()
        self.has_math = False
        self.has_mermaid = False
        self.has_bench = False
        self.md = (
            MarkdownIt("commonmark", {"html": True, "typographer": False})
            .enable("table")
            .enable("strikethrough")
            .use(front_matter_plugin)
            .use(colon_fence_plugin)
            .use(deflist_plugin)
            .use(dollarmath_plugin, double_inline=True)
        )
        self.md.block.ruler.before("paragraph", "myst_target", _target_rule)
        self.md.core.ruler.push("roles", self.roles_rule)
        r = self.md.renderer.rules
        r["fence"] = self.r_fence
        r["colon_fence"] = self.r_fence
        r["code_block"] = lambda t, i, o, e: code_block(t[i].content, "python")
        r["heading_open"] = self.r_heading_open
        r["heading_close"] = self.r_heading_close
        r["math_inline"] = self.r_math_inline
        r["math_inline_double"] = self.r_math_block
        r["math_block"] = self.r_math_block
        r["link_open"] = self.r_link_open
        r["table_open"] = lambda t, i, o, e: '<div class="table-wrap"><table>\n'
        r["table_close"] = lambda t, i, o, e: "</table></div>\n"
        r["front_matter"] = lambda t, i, o, e: ""
        r["myst_target"] = self.r_myst_target

    # ---- inline roles: text "{role}" followed by code_inline ----
    def roles_rule(self, state):
        for tok in state.tokens:
            if tok.type != "inline" or not tok.children:
                continue
            ch = tok.children
            out = []
            k = 0
            while k < len(ch):
                c = ch[k]
                if c.type == "text" and k + 1 < len(ch) and ch[k + 1].type == "code_inline":
                    m = re.search(r"\{([\w:-]+)\}$", c.content)
                    if m:
                        role, target = m.group(1), ch[k + 1].content
                        c.content = c.content[: m.start()]
                        out.append(c)
                        h = Token("html_inline", "", 0)
                        h.content = self.role_html(role, target)
                        out.append(h)
                        k += 2
                        continue
                out.append(c)
                k += 1
            tok.children = out

    def role_html(self, role: str, target: str) -> str:
        if role == "octicon":
            return ""
        if role in ("func", "class", "meth", "attr", "mod", "data", "obj", "exc", "py:func", "py:class"):
            short = target.startswith("~")
            t = target.lstrip("~")
            m = re.match(r"(.*?)\s*<(.+)>$", t)
            label = None
            if m:
                label, t = m.group(1), m.group(2)
            disp = label or (t.split(".")[-1] if short else t)
            if role in ("func", "meth") and not disp.endswith(")"):
                disp += "()"
            hit = API_PAGE.get(t) or API_PAGE.get(f"scorch.{t}")
            if hit:
                return f'<a class="xref" href="{rel(self.page, hit[0], hit[1])}"><code>{esc(disp)}</code></a>'
            return f"<code>{esc(disp)}</code>"
        if role == "doc":
            m = re.match(r"(.*?)\s*<(.+)>$", target)
            label, t = (m.group(1), m.group(2)) if m else (None, target)
            path = resolve_doc(self.page, t)
            label = label or title_text(self.titles.get(path, path))
            return f'<a href="{rel(self.page, path)}">{esc(label)}</a>'
        if role == "term":
            m = re.match(r"(.*?)\s*<(.+)>$", target)
            label, t = (m.group(1), m.group(2)) if m else (target, target)
            return f'<a class="term" href="{rel(self.page, "glossary", "term-" + slugify(t))}">{esc(label)}</a>'
        if role == "math":
            self.has_math = True
            return f'<span class="math" data-tex="{esc(target)}">{esc(target)}</span>'
        if role == "ref":
            m = re.match(r"(.*?)\s*<(.+)>$", target)
            label, t = (m.group(1), m.group(2)) if m else (None, target)
            if t not in LABELS:
                raise SystemExit(f"{self.page}: {{ref}} to unknown target {t!r}")
            page, heading = LABELS[t]
            text = label or title_text(heading)
            href = f"#{t}" if page == self.page else rel(self.page, page, t)
            return f'<a href="{href}">{esc(text)}</a>'
        raise SystemExit(f"{self.page}: unknown role {{{role}}}; website/build.py renders the roles listed in docs/README.md")

    # ---- MyST targets: "(label)=" ----
    def r_myst_target(self, tokens, idx, options, env):
        """A target names the next block. When that block is a heading whose id would
        be the label anyway, the heading carries it (as in Sphinx); otherwise an empty
        span does, and the label is reserved so no heading takes the same id."""
        label = tokens[idx].meta["label"]
        nxt = tokens[idx + 1] if idx + 1 < len(tokens) else None
        if (nxt is not None and nxt.type == "heading_open"
                and slugify(tokens[idx + 2].content) == label and label not in self.ids):
            return ""
        self.ids.add(label)
        return f'<span class="target" id="{esc(label)}"></span>\n'

    # ---- headings ----
    def r_heading_open(self, tokens, idx, options, env):
        tok = tokens[idx]
        level = int(tok.tag[1])
        text = tokens[idx + 1].content
        hid = slugify(text)
        base, n = hid, 2
        while hid in self.ids:
            hid = f"{base}-{n}"
            n += 1
        self.ids.add(hid)
        tok.attrSet("id", hid)
        if level in (2, 3):
            self.headings.append((level, hid, self.md.renderInline(text)))
        return f'<{tok.tag} id="{hid}">'

    def r_heading_close(self, tokens, idx, options, env):
        tok = tokens[idx]
        open_tok = tokens[idx - 2]
        hid = open_tok.attrGet("id")
        if tok.tag == "h1":
            return f"</{tok.tag}>\n"
        return f'<a class="anchor" href="#{hid}" aria-label="Link to this section">#</a></{tok.tag}>\n'

    # ---- math ----
    def r_math_inline(self, tokens, idx, options, env):
        self.has_math = True
        return f'<span class="math" data-tex="{esc(tokens[idx].content)}">{esc(tokens[idx].content)}</span>'

    def r_math_block(self, tokens, idx, options, env):
        self.has_math = True
        return f'<div class="math math-display" data-tex="{esc(tokens[idx].content)}">{esc(tokens[idx].content)}</div>\n'

    # ---- links ----
    def r_link_open(self, tokens, idx, options, env):
        tok = tokens[idx]
        href = tok.attrGet("href") or ""
        if not re.match(r"^[a-z]+:|^#|^/", href):
            m = re.match(r"(.*?\.md)(#.*)?$", href)
            if m:
                path = resolve_doc(self.page, m.group(1))
                if (DOCS / f"{path}.md").exists():
                    href = rel(self.page, path) + (m.group(2) or "")
                else:
                    href = f"{REPO_URL}/blob/main/docs/source/{path}.md"
            elif not href.startswith("_static"):
                # a repo path (examples/, bench/) relative to docs/source
                target = resolve_doc(self.page, href)
                if not (DOCS / target).exists():
                    stripped = re.sub(r"^(\.\./)+", "", href)
                    href = f"{REPO_URL}/tree/main/{stripped}"
        attrs = f' href="{esc(href)}"'
        if href.startswith("http"):
            attrs += ' rel="noopener"'
        return f"<a{attrs}>"

    # ---- fences and directives ----
    def r_fence(self, tokens, idx, options, env):
        tok = tokens[idx]
        info = tok.info.strip()
        m = re.match(r"^\{([\w:-]+)\}\s*(.*)$", info)
        if not m:
            lang = info.split()[0] if info else ""
            return code_block(tok.content, lang)
        name, arg = m.group(1), m.group(2)
        body, opts = self.split_options(tok.content)
        return self.directive(name, arg, body, opts)

    @staticmethod
    def split_options(content: str):
        lines = content.split("\n")
        opts = {}
        k = 0
        while k < len(lines) and re.match(r"^:[\w-]+:", lines[k].strip()):
            om = re.match(r"^:([\w-]+):\s*(.*)$", lines[k].strip())
            opts[om.group(1)] = om.group(2)
            k += 1
        return "\n".join(lines[k:]).strip("\n"), opts

    def sub(self, text: str) -> str:
        r = Renderer(self.page, self.titles)
        r.ids = self.ids
        out = r.md.render(text)
        self.headings += r.headings
        self.has_math |= r.has_math
        self.has_mermaid |= r.has_mermaid
        self.has_bench |= r.has_bench
        return out

    ADMON = {"note": "Note", "tip": "Tip", "warning": "Warning", "important": "Important", "caution": "Caution",
             "seealso": "See also", "attention": "Attention", "danger": "Danger", "hint": "Hint", "error": "Error"}

    def directive(self, name, arg, body, opts):
        if name in self.ADMON or name == "admonition":
            title = arg if name == "admonition" else self.ADMON[name]
            kind = name if name != "admonition" else (opts.get("class", "note").split()[0] if opts.get("class") else "note")
            return (f'<aside class="admonition admonition-{esc(kind)}"><p class="admonition-title">{self.md.renderInline(title)}</p>'
                    f"{self.sub(body)}</aside>\n")
        if name == "toctree":
            if "hidden" in opts:
                return ""
            _, _, entries = parse_toctree(body)
            items = "".join(
                f'<li><a href="{rel(self.page, resolve_doc(self.page, t))}">{esc(lab or self.titles.get(resolve_doc(self.page, t), t))}</a></li>'
                for lab, t in entries)
            return f'<ul class="toctree">{items}</ul>\n'
        if name == "mermaid":
            self.has_mermaid = True
            return f'<figure class="diagram"><pre class="mermaid">{esc(body)}</pre></figure>\n'
        if name in ("code-block", "code", "sourcecode"):
            return code_block(body, arg or "python")
        if name == "literalinclude":
            return code_block(*self.literalinclude(arg, opts))
        if name == "eval-rst":
            return self.eval_rst(body)
        if name == "grid":
            return f'<div class="card-grid">{self.sub(body)}</div>\n'
        if name == "grid-item-card":
            title = self.md.renderInline(re.sub(r"\{octicon\}`[^`]*`\s*", "", arg).strip())
            if "link" not in opts:
                return f'<div class="card"><p class="card-title">{title}</p>{self.sub(body)}</div>\n'
            # sphinx-design's :link: makes the whole card a link: the title is the link,
            # and its ::after box covers the card (docs.css)
            return (f'<div class="card card-linked"><p class="card-title"><a class="card-link" '
                    f'href="{esc(self.card_href(opts))}">{title}</a></p>{self.sub(body)}</div>\n')
        if name == "bench-results":
            unknown = set(opts) - {"design", "workloads"}
            if unknown:
                raise SystemExit(f"{self.page}: {{bench-results}}: unsupported option(s) {sorted(unknown)}")
            self.has_bench = True
            workloads = opts.get("workloads", "").split() or list(dict.fromkeys(r["workload"] for r in bench_runs()))
            design = opts.get("design", "A")
            for w in workloads:   # a workload no machine has stops the build
                bench_figure(w, design, self.page)
            self.bench_sets = getattr(self, "bench_sets", 0) + 1
            title = {r["workload"]: r["title"] for r in bench_runs()}

            def panel(m):
                have = {r["workload"] for r in bench_runs() if bench_machine(r) == m}
                out = [bench_figure(w, design, self.page, machine=m) for w in workloads if w in have]
                missing = [title[w] for w in workloads if w not in have]
                if missing:
                    out.append(f'<p class="bx-note">Not measured on this machine: {esc("; ".join(missing))}.</p>\n')
                return "".join(out)
            return bench_set(f"d{self.bench_sets}", panel)
        if name == "glossary":
            return self.glossary(body)
        if name == "contents":
            return ""
        if name == "math":
            self.has_math = True
            return f'<div class="math math-display" data-tex="{esc(body)}">{esc(body)}</div>\n'
        raise SystemExit(f"{self.page}: unknown directive {{{name}}}; website/build.py renders the directives listed in docs/README.md")

    def card_href(self, opts):
        """The address a card's ``:link:`` names, read by its ``:link-type:`` as
        sphinx-design reads it: ``url`` (the default), ``doc`` (a page, relative to this
        one) or ``ref`` (a label). A page or label that does not exist stops the build."""
        link, kind = opts["link"].strip(), opts.get("link-type", "url").strip()
        if kind == "url":
            return link
        if kind == "doc":
            path = resolve_doc(self.page, link)
            if not (DOCS / f"{path}.md").exists():
                raise SystemExit(f"{self.page}: card :link: {link!r} names no page")
            return rel(self.page, path)
        if kind == "ref":
            if link not in LABELS:
                raise SystemExit(f"{self.page}: card :link: {link!r} names no label")
            page, _ = LABELS[link]
            return f"#{link}" if page == self.page else rel(self.page, page, link)
        raise SystemExit(f"{self.page}: card :link-type: {kind!r} is not url, doc or ref")

    INCLUDE_OPTIONS = {"language", "lines", "start-after", "start-at", "end-before", "end-at",
                       "dedent"}
    INCLUDE_LANGUAGE = {".py": "python", ".sh": "bash", ".cpp": "cpp", ".h": "cpp",
                        ".toml": "toml", ".yaml": "yaml", ".yml": "yaml", ".json": "json"}

    def literalinclude(self, arg, opts):
        """Sphinx's ``literalinclude`` for the options docs/README.md lists. The file is
        relative to the page, or to docs/source when it starts with ``/``, and must be in
        the repository. ``:start-after:`` keeps the lines after the first line containing
        its text and ``:start-at:`` that line too; ``:end-before:`` keeps the lines before
        the next line containing its text and ``:end-at:`` that line too; then ``:lines:``
        (``2,4-6,9-``, numbered from 1) selects among those, and ``:dedent:`` removes the
        indentation the selected lines share (or, given a number, that many characters
        from each line), the order Sphinx applies them in. A missing file, an option not listed, a marker that is
        not found or a line number past the end stops the build. Returns
        ``(code, language)``."""
        where = f"{self.page}: {{literalinclude}} {arg}"
        unknown = set(opts) - self.INCLUDE_OPTIONS
        if unknown:
            raise SystemExit(f"{where}: unsupported option(s) {sorted(unknown)}")
        base = DOCS if arg.startswith("/") else (DOCS / self.page).parent
        path = (base / arg.lstrip("/")).resolve()
        if REPO not in path.parents or not path.is_file():
            raise SystemExit(f"{where}: no such file in the repository")
        lines = path.read_text().splitlines()
        for first, second in (("start-after", "start-at"), ("end-before", "end-at")):
            if first in opts and second in opts:
                raise SystemExit(f"{where}: :{first}: and :{second}: cannot be combined")
        for key, keep_marker in (("start-after", False), ("start-at", True)):
            if key in opts:
                hit = next((i for i, ln in enumerate(lines) if opts[key] in ln), None)
                if hit is None:
                    raise SystemExit(f"{where}: {key} text not found: {opts[key]!r}")
                lines = lines[hit if keep_marker else hit + 1:]
        for key, keep_marker in (("end-before", False), ("end-at", True)):
            if key in opts:
                # end-at may not match the line start-at kept: Sphinx searches after it.
                skip = 1 if key == "end-at" and "start-at" in opts else 0
                hit = next((i for i, ln in enumerate(lines) if i >= skip and opts[key] in ln),
                           None)
                if hit is None:
                    raise SystemExit(f"{where}: {key} text not found: {opts[key]!r}")
                lines = lines[:hit + 1 if keep_marker else hit]
        if "lines" in opts:
            keep = []
            for part in opts["lines"].split(","):
                m = re.fullmatch(r"\s*(\d*)\s*(-?)\s*(\d*)\s*", part)
                if not m or not (m.group(1) or m.group(3)) or (m.group(2) == "" and m.group(3)):
                    raise SystemExit(f"{where}: cannot read :lines: {opts['lines']!r}")
                a = int(m.group(1) or 1)
                b = a if not m.group(2) else int(m.group(3) or len(lines))
                if not 1 <= a <= b <= len(lines):
                    raise SystemExit(f"{where}: :lines: {part.strip()} is outside the "
                                     f"{len(lines)} lines selected")
                keep += lines[a - 1:b]
            lines = keep
        if not any(ln.strip() for ln in lines):
            raise SystemExit(f"{where}: the selection is empty")
        if "dedent" in opts:
            if not opts["dedent"]:
                lines = textwrap.dedent("\n".join(lines)).splitlines()
            elif opts["dedent"].isdigit():
                n = int(opts["dedent"])
                if any(ln[:n].strip() for ln in lines):
                    raise SystemExit(f"{where}: :dedent: {n} would remove code")
                lines = [ln[n:] for ln in lines]
            else:
                raise SystemExit(f"{where}: cannot read :dedent: {opts['dedent']!r}")
        language = opts.get("language") or self.INCLUDE_LANGUAGE.get(path.suffix, "text")
        return "\n".join(lines) + "\n", language

    def glossary(self, body):
        """A glossary in either form Sphinx accepts: ``term`` then ``: definition``
        (continuation lines indented), or ``term`` then an indented definition."""
        out, term, defn = [], None, []

        def flush():
            if term is None:
                return
            first, rest = (defn[0], defn[1:]) if defn else ("", [])
            text = first + ("\n" + textwrap.dedent("\n".join(rest)) if rest else "")
            tid = "term-" + slugify(term)
            out.append(f'<dt id="{tid}">{esc(term)}<a class="anchor" href="#{tid}" aria-label="Link to this term">#</a></dt>'
                       f'<dd>{self.sub(textwrap.dedent(text).strip())}</dd>')

        for ln in body.splitlines():
            if ln.startswith(": ") and term is not None and not defn:
                defn.append(ln[2:])
            elif ln.strip() and not ln.startswith((" ", "\t")):
                flush()
                term, defn = ln.strip(), []
            else:
                defn.append(ln)
        flush()
        return f'<dl class="glossary">{"".join(out)}</dl>\n'

    # ---- API reference from docstrings ----
    def eval_rst(self, body):
        parts = []
        for m in re.finditer(r"^\.\.\s+(autofunction|autoclass|automethod|autodata)::\s+(\S+)", body, re.M):
            obj = API.get(m.group(2))
            if not obj:
                parts.append(f'<p class="api-missing">No docstring found for <code>{esc(m.group(2))}</code>.</p>')
                continue
            parts.append(self.api_obj(obj))
        return "\n".join(parts)

    def api_obj(self, obj):
        name = obj["name"]
        mod, _, short = name.rpartition(".")
        kind = obj["kind"]
        self.headings.append((3, name, f"<code>{esc(short)}</code>"))
        sig = format_sig(obj.get("signature", ""), len(name))
        bases = ""
        if obj.get("bases"):
            bases = f'<p class="api-bases">Bases: {", ".join(f"<code>{esc(b)}</code>" for b in obj["bases"])}</p>'
        mem = ""
        for m in obj.get("members", []):
            mid = f"{name}.{m['name']}"
            msig = format_sig(m.get("signature", ""), len(m["name"])) if m["kind"] in ("method", "staticmethod", "classmethod") else ""
            if m["kind"] == "attribute" and m.get("signature"):
                msig = f'<span class="api-ann">{esc(m["signature"])}</span>'  # its annotation: ": str"
            mdoc = render_docstring(m.get("doc", ""), self.page) if m.get("doc") else ""
            label = {"property": "property", "attribute": "attribute", "staticmethod": "static method", "classmethod": "class method"}.get(m["kind"], "method")
            mem += (f'<section class="api-member" id="{esc(mid)}"><div class="api-sig api-sig-member"><span class="api-kind">{label}</span>'
                    f'<code><span class="api-name">{esc(m["name"])}</span>{msig}</code><a class="anchor" href="#{esc(mid)}" aria-label="Link to {esc(m["name"])}">#</a></div>'
                    + (f'<div class="api-doc">{mdoc}</div>' if mdoc else "") + '</section>')
        return (f'<section class="api-obj" id="{esc(name)}"><div class="api-sig"><span class="api-kind">{"class" if kind == "class" else "function"}</span>'
                f'<code><span class="api-mod">{esc(mod)}.</span><span class="api-name">{esc(short)}</span>{sig}</code>'
                f'<a class="anchor" href="#{esc(name)}" aria-label="Link to {esc(short)}">#</a></div>{bases}'
                f'<div class="api-doc">{render_docstring(obj.get("doc", ""), self.page)}</div>{mem}</section>')


def split_top(s: str):
    out, depth, cur, q = [], 0, "", None
    for ch in s:
        if q:
            cur += ch
            if ch == q:
                q = None
            continue
        if ch in "'\"":
            q = ch
        if ch in "([{":
            depth += 1
        if ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def format_sig(sig: str, name_len: int) -> str:
    if not sig:
        return ""
    sig = re.sub(r"'([^']*)'", r"\1", sig)
    m = re.match(r"^\((.*)\)(\s*->\s*(.*))?$", sig, re.S)
    if not m:
        return f'<span class="api-params">{esc(sig)}</span>'
    params, ret = m.group(1), m.group(3)
    ps = split_top(params) if params.strip() else []

    def p_html(p):
        pm = re.match(r"^(\*{0,2}[\w/]+|\*|/)(\s*:\s*([^=]+?))?(\s*=\s*(.+))?$", p)
        if not pm:
            return f'<span class="p">{esc(p)}</span>'
        out = f'<span class="pn">{esc(pm.group(1))}</span>'
        if pm.group(3):
            out += f'<span class="pt">: {esc(pm.group(3).strip())}</span>'
        if pm.group(5):
            out += f'<span class="pd"> = {esc(pm.group(5).strip())}</span>'
        return out

    flat = len(params) + name_len + (len(ret) if ret else 0) > 72
    if flat and ps:
        inner = "".join(f'\n    {p_html(p)},' for p in ps) + "\n"
    else:
        inner = ", ".join(p_html(p) for p in ps)
    r = f'<span class="pr"> → {esc(ret)}</span>' if ret else ""
    return f'<span class="api-params">({inner})</span>{r}'


# ---------------------------------------------------------------------------
# NumPy docstrings
# ---------------------------------------------------------------------------

SECTIONS = {"Parameters", "Returns", "Yields", "Raises", "Warns", "Attributes", "Other Parameters", "Examples",
            "Example", "Notes", "See Also", "References", "Methods", "Warnings", "Keyword Arguments", "Note"}
PARAM_SECTIONS = {"Parameters", "Returns", "Yields", "Raises", "Warns", "Attributes", "Other Parameters", "Keyword Arguments"}


def rst_inline(text: str, page: str) -> str:
    s = esc(text, quote=False)
    codes = []

    def keep(h):
        codes.append(h)
        return f"\x00{len(codes) - 1}\x00"

    def role(m):
        r, t = m.group(1), html.unescape(m.group(2))
        short = t.startswith("~")
        t = t.lstrip("~")
        lm = re.match(r"(.*?)\s*<(.+)>$", t)
        label = None
        if lm:
            label, t = lm.group(1), lm.group(2)
        disp = label or (t.split(".")[-1] if short else t)
        if r in ("func", "meth") and not disp.endswith(")"):
            disp += "()"
        hit = API_PAGE.get(t) or API_PAGE.get(f"scorch.{t}")
        if hit:
            return keep(f'<a class="xref" href="{rel(page, hit[0], hit[1])}"><code>{esc(disp)}</code></a>')
        return keep(f"<code>{esc(disp)}</code>")

    s = re.sub(r"``(.+?)``", lambda m: keep(f"<code>{m.group(1)}</code>"), s)
    s = re.sub(r":(?:py:)?(func|meth|class|attr|mod|data|obj|exc|term|ref|doc):`([^`]+)`", role, s)
    s = re.sub(r"`([^`<]+?)\s*&lt;(https?://[^&]+)&gt;`_+", lambda m: keep(f'<a href="{m.group(2)}">{m.group(1)}</a>'), s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)([^*]+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", s)
    s = re.sub(r"`([^`]+)`", lambda m: keep(f"<code>{m.group(1)}</code>"), s)
    s = re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], s)
    return s


def dedent(lines):
    ind = min((len(l) - len(l.lstrip()) for l in lines if l.strip()), default=0)
    return [l[ind:] for l in lines]


def rst_blocks(lines, page: str) -> str:
    out = []
    lines = dedent(lines)
    k = 0
    while k < len(lines):
        ln = lines[k]
        if not ln.strip():
            k += 1
            continue
        if ln.lstrip().startswith(">>>"):
            blk = []
            while k < len(lines) and lines[k].strip():
                blk.append(lines[k])
                k += 1
            out.append(code_block("\n".join(dedent(blk)), "pycon"))
            continue
        m = re.match(r"^\.\.\s+(code-block|code|sourcecode)::\s*(\w*)", ln.strip())
        if m:
            k += 1
            blk = []
            while k < len(lines) and (not lines[k].strip() or lines[k].startswith((" ", "\t"))):
                if not re.match(r"^\s+:\w+:", lines[k]):
                    blk.append(lines[k])
                k += 1
            out.append(code_block("\n".join(dedent(blk)).strip("\n"), m.group(2) or "python"))
            continue
        m = re.match(r"^\.\.\s+(note|warning|tip|important|seealso)::\s*(.*)$", ln.strip())
        if m:
            k += 1
            blk = [m.group(2)] if m.group(2) else []
            while k < len(lines) and (not lines[k].strip() or lines[k].startswith((" ", "\t"))):
                blk.append(lines[k])
                k += 1
            title = Renderer.ADMON.get(m.group(1), m.group(1).title())
            out.append(f'<aside class="admonition admonition-{m.group(1)}"><p class="admonition-title">{title}</p>{rst_blocks(blk, page)}</aside>')
            continue
        if re.match(r"^(\d+\.|[-*•])\s+", ln):
            ordered = bool(re.match(r"^\d+\.", ln))
            items = []
            while k < len(lines) and lines[k].strip():
                if re.match(r"^(\d+\.|[-*•])\s+", lines[k]):
                    items.append([re.sub(r"^(\d+\.|[-*•])\s+", "", lines[k])])
                elif items:
                    items[-1].append(lines[k].strip())
                k += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{rst_inline(' '.join(it), page)}</li>" for it in items) + f"</{tag}>")
            continue
        para = []
        while k < len(lines) and lines[k].strip() and not lines[k].lstrip().startswith(">>>"):
            if para and re.match(r"^(\d+\.|[-*•])\s+", lines[k]) and not lines[k].startswith(" "):
                break
            if lines[k].startswith((" ", "\t")) and para and para[-1].rstrip().endswith("::"):
                break
            para.append(lines[k])
            k += 1
        text = " ".join(p.strip() for p in para)
        literal = text.endswith("::")
        if literal:
            # reST: "text::" ends "text:", "text ::" ends "text", and "::" alone is dropped
            before = text[:-2]
            text = before.rstrip() if not before or before[-1].isspace() else before + ":"
        if text.strip():
            out.append(f"<p>{rst_inline(text, page)}</p>")
        if literal:
            while k < len(lines) and not lines[k].strip():
                k += 1
            blk = []
            while k < len(lines) and (not lines[k].strip() or lines[k].startswith((" ", "\t"))):
                blk.append(lines[k])
                k += 1
            if blk:
                out.append(code_block("\n".join(dedent(blk)).strip("\n"), "python"))
    return "\n".join(out)


def param_entries(lines):
    """Split a parameter section into (head, [description lines]) at zero indent."""
    lines = dedent(lines)
    out = []
    for ln in lines:
        if ln.strip() and not ln.startswith((" ", "\t")):
            out.append((ln.strip(), []))
        elif out:
            out[-1][1].append(ln)
    return out


def render_params(lines, page, returns=False) -> str:
    items = []
    for head, desc in param_entries(lines):
        m = re.match(r"^(.+?)\s+:\s+(.+)$", head)
        if m:
            name, typ = m.group(1), m.group(2)
        elif returns:
            name, typ = "", head
        else:
            name, typ = head, ""
        # nested "name : type" entries inside a description (as under **kwargs)
        d = dedent(desc)
        nested_idx = [i for i, l in enumerate(d) if l and not l.startswith(" ") and re.match(r"^[\w*][\w, *]*\s+:\s+\S", l)]
        if nested_idx and any(l.startswith("    ") for l in d):
            first = nested_idx[0]
            body = rst_blocks(d[:first], page) + f'<dl class="params params-nested">{render_params(d[first:], page)}</dl>'
        else:
            body = rst_blocks(desc, page)
        dt = ""
        if name:
            dt += f'<code class="pn">{esc(name)}</code>'
        if typ:
            dt += f'<span class="pt">{rst_inline(typ, page)}</span>'
        items.append(f"<dt>{dt}</dt><dd>{body}</dd>")
    return "".join(items)


def render_docstring(doc: str, page: str) -> str:
    if not doc:
        return ""
    lines = doc.splitlines()
    secs = [("", [])]
    k = 0
    while k < len(lines):
        if k + 1 < len(lines) and lines[k].strip() in SECTIONS and re.fullmatch(r"-{3,}", lines[k + 1].strip()):
            secs.append((lines[k].strip(), []))
            k += 2
            continue
        secs[-1][1].append(lines[k])
        k += 1
    out = []
    for title, body in secs:
        if not any(l.strip() for l in body):
            continue
        if title == "":
            out.append(rst_blocks(body, page))
        elif title in PARAM_SECTIONS:
            out.append(f'<div class="api-section"><p class="api-section-title">{title}</p><dl class="params">'
                       f'{render_params(body, page, returns=title in ("Returns", "Yields", "Raises", "Warns"))}</dl></div>')
        elif title == "See Also":
            items = []
            for head, desc in param_entries(body):
                for nm in [x.strip() for x in head.split(":")[0].split(",") if x.strip()]:
                    hit = API_PAGE.get(nm) or API_PAGE.get(f"scorch.{nm}")
                    link = f'<a class="xref" href="{rel(page, hit[0], hit[1])}"><code>{esc(nm)}</code></a>' if hit else f"<code>{esc(nm)}</code>"
                    d = head.split(":", 1)[1].strip() if ":" in head else " ".join(x.strip() for x in desc)
                    items.append(f"<li>{link}{(' – ' + rst_inline(d, page)) if d else ''}</li>")
            out.append(f'<div class="api-section"><p class="api-section-title">See also</p><ul class="seealso">{"".join(items)}</ul></div>')
        else:
            out.append(f'<div class="api-section"><p class="api-section-title">{title}</p>{rst_blocks(body, page)}</div>')
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def label_cells(body: str) -> str:
    """Give each body cell of a table its column's name (``data-label``), so a narrow
    screen can show each row as a block with every value under its column's name."""
    def table(m):
        t = m.group(0)
        head = re.search(r"<thead>(.*?)</thead>", t, re.S)
        if not head:
            return t
        names = [text_of(h) for h in re.findall(r"<th[^>]*>(.*?)</th>", head.group(1), re.S)]

        def row(r):
            k = iter(range(len(names) + 100))

            def cell(c):
                i = next(k)
                if i < len(names) and names[i]:
                    return f'<td data-label="{esc(names[i])}"{c.group(1) or ""}>'
                return c.group(0)
            return re.sub(r"<td(\s[^>]*)?>", cell, r.group(0))
        return t[:head.end()] + re.sub(r"<tr>.*?</tr>", row, t[head.end():], flags=re.S)
    return re.sub(r'<div class="table-wrap"><table>.*?</table></div>', table, body, flags=re.S)


TEX_SYMBOLS = {"sum": "∑", "prod": "∏", "times": "×", "cdot": "·", "in": "∈", "notin": "∉", "odot": "⊙",
               "otimes": "⊗", "neq": "≠", "ne": "≠", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥",
               "approx": "≈", "infty": "∞", "top": "ᵀ", "lVert": "‖", "rVert": "‖", "lvert": "|",
               "rvert": "|", "to": "→", "rightarrow": "→", "leftarrow": "←", "ldots": "…", "dots": "…",
               "cdots": "⋯", "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
               "lambda": "λ", "mu": "μ", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "Sigma": "Σ",
               "log": "log", "exp": "exp", "max": "max", "min": "min", "sqrt": "√", ",": " ", ";": " ",
               "quad": " ", "qquad": "  ", "!": "", "{": "{", "}": "}", "forall": "∀", "exists": "∃",
               "big": "", "Big": "", "bigl": "", "bigr": "", "Bigl": "", "Bigr": "", "left": "", "right": ""}
TEX_BLACKBOARD = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "C": "ℂ"}


def tex_text(tex: str) -> str:
    """Inline TeX as plain text, for search snippets and page descriptions: the
    commands the docs use become their Unicode symbols ("n \\times n" is "n × n") and
    groups lose their braces ("A_{ij}" is "A_ij"). An expression with a command
    not listed here stays as written."""
    t = re.sub(r"\\mathbb\{(\w)\}", lambda m: TEX_BLACKBOARD.get(m.group(1), m.group(1)), tex)
    t = re.sub(r"\\(?:text|mathrm|mathsf|mathit|mathbf|operatorname|mathrel)\s*(?:\{([^{}]*)\}|(\w))",
               lambda m: m.group(1) if m.group(1) is not None else m.group(2), t)
    t = re.sub(r"\\hat\{(\w)\}|\\hat\s*(\w)", lambda m: (m.group(1) or m.group(2)) + "\u0302", t)
    t = re.sub(r"\^\s*\\top\b", "ᵀ", t)
    t = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", t)
    if any(c not in TEX_SYMBOLS for c in re.findall(r"\\([A-Za-z]+)", t)):
        return tex
    t = re.sub(r"\\([A-Za-z]+|[,;!{}])", lambda m: TEX_SYMBOLS[m.group(1)], t)
    t = re.sub(r"(?<!\\)[{}]", "", t)
    return re.sub(r"\s+", " ", t).strip()


BLOCK_TAG = re.compile(r"</?(p|div|section|aside|figure|blockquote|details|summary|h[1-6]|ul|ol|li|dl|dt|dd"
                       r"|table|thead|tbody|tr|td|th|br|hr)\b[^>]*>")


def text_of(html_s: str) -> str:
    """The text a reader sees in ``html_s``: block elements separate words, inline
    elements (code, links, emphasis) do not, and code blocks, callout notes, the
    "#" section links and the API entries' kind labels are left out."""
    s = html_s.replace("<wbr>", "")
    s = re.sub(r'<ol class="callouts">.*?</ol>', " ", s, flags=re.S)
    s = re.sub(r"<(script|style|pre)[^>]*>.*?</\1>", " ", s, flags=re.S)
    s = re.sub(r'<a class="anchor"[^>]*>.*?</a>|<span class="api-kind">.*?</span>', "", s, flags=re.S)
    s = re.sub(r'<(span|div) class="math[^"]*" data-tex="([^"]*)">.*?</\1>',
               lambda m: f" {esc(tex_text(html.unescape(m.group(2))))} " if m.group(1) == "div"
               else esc(tex_text(html.unescape(m.group(2)))), s, flags=re.S)
    s = BLOCK_TAG.sub(" ", s)
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def code_pane(path, body):
    """Whether docs.js puts the page's code in a pane beside its text on a wide screen:
    the tutorials, each a sequence of code blocks that run in order as one script. Guide
    and API pages tie each short example to the sentence before it, so their code stays
    in the text."""
    return path.startswith("tutorials/") and '<div class="code' in body


def docs_page(path, title, body, toc, sections, flat, root, has_math, has_mermaid, crumbs, has_bench=False):
    cur_section = next((cap for cap, ps in sections if path in ps), "")
    # two pages with one title ("Operations" in the guide and the API reference) are
    # told apart in the browser's tabs and history by their section
    tab_title = title_text(title)
    if tab_title in SHARED_TITLES and cur_section:
        tab_title += f" – {cur_section}"
    side = []
    for cap, ps in sections:
        items = "".join(
            f'<li><a href="{rel(path, p)}"{CUR if p == path else ""}>{title_html(TITLES.get(p, p))}</a></li>'
            for p in ps)
        open_ = " open" if cap == cur_section or not cur_section else ""
        side.append(f'<details class="side-group"{open_}><summary>{esc(cap)}</summary><ul>{items}</ul></details>')
    toc_html = ""
    if toc:
        toc_html = '<p class="toc-title">On this page</p><ul>' + "".join(
            f'<li class="toc-l{lv}"><a href="#{hid}">{txt}</a></li>' for lv, hid, txt in toc) + "</ul>"
    k = flat.index(path) if path in flat else -1
    pager = ""
    if k >= 0:
        prev_ = flat[k - 1] if k > 0 else None
        next_ = flat[k + 1] if k + 1 < len(flat) else None
        if prev_:
            pager += f'<a class="pager-prev" href="{rel(path, prev_)}"><span>Previous</span>{title_html(TITLES[prev_])}</a>'
        if next_:
            pager += f'<a class="pager-next" href="{rel(path, next_)}"><span>Next</span>{title_html(TITLES[next_])}</a>'
    crumb = " / ".join([f'<a href="{rel(path, "index")}">Docs</a>'] + [esc(c) for c in crumbs])
    extra_head = ""
    extra_js = ""
    if has_math:
        extra_head += f'<link rel="stylesheet" href="{root}assets/vendor/katex/katex.min.css">'
        extra_js += f'<script src="{root}assets/vendor/katex/katex.min.js"></script>'
    if has_mermaid:
        extra_js += f'<script src="{root}assets/vendor/mermaid.min.js"></script>'
    if has_bench:
        extra_head += f'<link rel="stylesheet" href="{root}assets/css/bench.css">'
        extra_js += f'<script src="{root}assets/js/bench-data.js"></script><script src="{root}assets/js/bench.js"></script>'
    src_path = "index.md" if path == "index" else f"{path}.md"
    edit = (f'<p class="edit"><a href="{REPO_URL}/blob/main/docs/source/{src_path}">View the source of this page on GitHub</a></p>'
            if path != "index" else "")
    return f"""<!DOCTYPE html>
<html lang="en" data-root="{root}" data-page="docs">
<head>
{head(root, page_url(path), title_text(title), first_paragraph(path) or "A sparse tensor compiler for PyTorch", True)}
<title>{esc(tab_title)} – Scorch</title>
<link rel="stylesheet" href="{root}assets/css/docs.css">{extra_head}
</head>
<body class="docs">
{nav(root, path)}
<div class="docs-layout">
  <aside class="docs-sidebar" id="sidebar" aria-label="Documentation sections">
    <nav>{''.join(side)}</nav>
  </aside>
  <main id="main" class="docs-main">
    <nav class="crumbs" aria-label="Breadcrumb">{crumb}</nav>
    <article class="prose"{" data-panes" if code_pane(path, body) else ""}>
{body}
    </article>
    <nav class="pager" aria-label="Previous and next page">{pager}</nav>
    {edit}
  </main>
  <aside class="docs-toc" aria-label="On this page">{toc_html}</aside>
</div>
{footer(root)}
{SEARCH_DIALOG}
<script src="{root}assets/js/site.js"></script>{extra_js}
<script src="{root}assets/js/docs.js"></script>
</body>
</html>
"""


TITLES: dict = {}
SHARED_TITLES: set = set()   # titles more than one docs page has


def build_docs():
    sections = build_nav()
    flat = [p for _, ps in sections for p in ps]
    all_md = sorted(str(p.relative_to(DOCS))[:-3] for p in DOCS.rglob("*.md"))
    for p in all_md:
        TITLES[p] = doc_title(p)
    TITLES["index"] = "Documentation"
    seen = [title_text(TITLES[p]) for p in all_md]
    SHARED_TITLES.update(t for t in seen if seen.count(t) > 1)
    collect_labels(all_md)
    api_index()
    search = []
    section_of = {p: cap for cap, ps in sections for p in ps}
    for path in all_md:
        if path == "index":
            continue
        text = (DOCS / f"{path}.md").read_text()
        r = Renderer(path, TITLES)
        body = label_cells(r.md.render(text))
        root = "../" * (path.count("/") + 1)
        crumbs = [section_of.get(path, "")] if section_of.get(path) else []
        page = docs_page(path, TITLES[path], body, [h for h in r.headings if h[0] in (2, 3)], sections, flat, root,
                         r.has_math, r.has_mermaid, crumbs, r.has_bench)
        out = OUT / "docs" / f"{path}.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(page)
        # search entries: the page, then each h2/h3 section
        url = f"docs/{path}.html"
        parts = re.split(r'(<h[23] id="[^"]+">.*?</h[23]>)', body, flags=re.S)
        intro = text_of(parts[0])
        search.append({"t": title_text(TITLES[path]), "h": title_text(TITLES[path]), "u": url, "s": section_of.get(path, ""), "b": intro[:400]})
        for k in range(1, len(parts), 2):
            hm = re.match(r'<h[23] id="([^"]+)">(.*?)</h[23]>', parts[k], re.S)
            hid, htxt = hm.group(1), text_of(hm.group(2)).rstrip("#").strip()
            btxt = text_of(parts[k + 1]) if k + 1 < len(parts) else ""
            search.append({"t": title_text(TITLES[path]), "h": htxt, "u": f"{url}#{hid}", "s": f"{section_of.get(path, '')} / {title_text(TITLES[path])}".strip(" /"), "b": btxt[:400], "a": 1})
        for name, obj in API.items():
            if obj.get("page", "").removesuffix(".md") == path:
                search.append({"t": title_text(TITLES[path]), "h": name, "u": f"{url}#{name}", "s": "API reference", "b": text_of(render_docstring(obj.get("doc") or "", path))[:300], "a": 1})
                for m in obj.get("members", []):
                    full = f"{name}.{m['name']}"
                    search.append({"t": title_text(TITLES[path]), "h": full, "u": f"{url}#{full}", "s": "API reference", "b": text_of(render_docstring(m.get("doc") or "", path))[:300], "a": 1})
    # docs home: generated from the sections
    blocks = []
    for cap, ps in sections:
        rows = []
        for p in ps:
            first = first_paragraph(p)
            rows.append(f'<li><a href="{p}.html">{title_html(TITLES[p])}</a><p>{esc(first)}</p></li>')
        blocks.append(f'<section class="home-group"><h2 id="{slugify(cap)}">{esc(cap)}<a class="anchor" href="#{slugify(cap)}" aria-label="Link to this section">#</a></h2><ul>{"".join(rows)}</ul></section>')
    home_body = ('<h1>Documentation</h1>\n<p class="lede">Scorch is a sparse tensor compiler for PyTorch. Start with the installation guide and the '
                 'quickstart, then read the user guide for formats and operations, or the compiler section for how a kernel is generated.</p>\n'
                 + "\n".join(blocks))
    page = docs_page("index", "Documentation", home_body, [(2, slugify(c), esc(c)) for c, _ in sections], sections, flat, "../",
                     False, False, [])
    (OUT / "docs" / "index.html").write_text(page)
    (OUT / "docs" / "search-index.js").write_text("window.SCORCH_SEARCH = " + json.dumps(search, ensure_ascii=False) + ";\n")
    return len(all_md), len(search)


# ---------------------------------------------------------------------------
# Benchmark figures: the text and table here, the chart drawn by src/js/bench.js
# ---------------------------------------------------------------------------

_BENCH: list = []
# Past this many cells a figure with a row per cell is too long for the landing page;
# bench/report.py summarizes groups past the same count by their distribution.
BENCH_MANY = 24


def bench_cells(run: dict) -> int:
    return sum(len(g["cells"]) for g in run["groups"])


def bench_runs() -> list:
    """The runs in src/js/bench-data.js, which website/figures/benchmarks.py writes."""
    if not _BENCH:
        text = (SRC / "js" / "bench-data.js").read_text()
        _BENCH.extend(json.loads(text[text.index("["):text.rindex("]") + 1]))
    return _BENCH


def bench_machine(run: dict) -> str:
    """The processor a run was measured on, as the site names it."""
    return re.sub(r"\s+", " ", re.sub(r"\((R|TM)\)", "", run["env"]["cpu"])).strip()


def bench_machines() -> list:
    """Every machine in bench-data.js, in the order of its first run there."""
    out: list = []
    for r in bench_runs():
        if bench_machine(r) not in out:
            out.append(bench_machine(r))
    return out


def bench_set(key: str, panel) -> str:
    """``panel(machine)``'s HTML for every machine. With more than one, a tab per
    machine selects which panel shows (site.js's [data-tabs] handler); the first is
    shown until another is chosen. ``key`` makes the ids unique on the page."""
    machines = bench_machines()
    if len(machines) == 1:
        return panel(machines[0])
    threads = {}
    for r in bench_runs():
        threads.setdefault(bench_machine(r), r["env"]["threads"])
    tabs, panels = [], []
    for k, m in enumerate(machines):
        tid, pid, on = f"bxt-{key}-{k}", f"bxp-{key}-{k}", k == 0
        state = 'aria-selected="true"' if on else 'aria-selected="false" tabindex="-1"'
        tabs.append(f'<button class="bx-tab" role="tab" id="{tid}" aria-controls="{pid}" {state}>'
                    f'{esc(m)}<small>{threads[m]} threads</small></button>')
        panels.append(f'<div class="bx-machine" role="tabpanel" id="{pid}" aria-labelledby="{tid}"'
                      f'{"" if on else " hidden"}>{panel(m)}</div>')
    return (f'<div class="bx-set"><div class="bx-tabs" role="tablist" data-tabs aria-label="Machine">'
            f'{"".join(tabs)}</div>{"".join(panels)}</div>\n')


def _bfx(v: float) -> str:   # bench.js's fx
    return (f"{v:.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}") + "×"


def _bft(s: float) -> str:   # bench.js's ft
    if s < 1e-3:
        return f"{s * 1e6:.0f} µs"
    if s < 1:
        ms = s * 1e3
        return (f"{ms:.0f}" if ms >= 100 else f"{ms:.1f}" if ms >= 10 else f"{ms:.2f}") + " ms"
    return f"{s:.2f} s"


def bench_figure(workload: str, design: str, page: str | None, compact: bool = False, table: bool = True,
                 machine: str | None = None) -> str:
    """One workload's figure: heading, what it shows, the counts (form B), the chart's
    container, the machine and the method, and every number as a table. ``design`` is
    A (every implementation in every cell) or B (Scorch against the fastest other).
    A run whose form is ``scatter`` (one implementation against PyTorch on many inputs)
    has one figure for both: a panel per group, each input a dot, with the counts.
    ``compact`` leaves out the chart, and ``table=False`` the table; either links to
    the docs page that has them. ``machine`` picks the run measured on that machine;
    None, the first run of the workload."""
    run = next((r for r in bench_runs() if r["workload"] == workload
                and machine in (None, bench_machine(r))), None)
    if run is None:
        on = f" on {machine}" if machine else ""
        raise SystemExit(f"{page}: no benchmark results for {workload!r}{on} in src/js/bench-data.js")
    if design not in ("A", "B"):
        raise SystemExit(f"{page}: benchmark figure design {design!r} is not A or B")
    pct = f"±{100 * run['noise']:.1f}%"
    scatter = run.get("form") == "scatter"
    if scatter:
        what = ("Each dot is one matrix, placed by its number of nonzeros (across) and Scorch's speedup "
                "over PyTorch (up). Above 1×, Scorch is faster; below, slower; gray, within the machine's noise.")
    elif design == "A":
        what = f"Each marker is one implementation's speedup over {run['baseline']}; the right column compares Scorch, drop-in, with the fastest other implementation."
    else:
        what = (f"Scorch, drop-in, against the fastest other implementation in each case, {run['baseline']} included. "
                "Right of 1×, Scorch is faster; left, slower; gray, within the machine's noise.")
    if compact:
        what = (f"Scorch, drop-in, against the fastest other implementation in each of {bench_cells(run)} cases, "
                f"{run['baseline']} included.")
    form = "S" if scatter else design
    attrs = "" if compact else (f' data-bench-design="{form}" data-bench-workload="{esc(workload)}"'
                                f' data-bench-machine="{esc(run["env"]["cpu"])}"')
    cls = "bx" + (" bx-compact" if compact else "") + (" bx-wide" if scatter and not compact else "")
    out = [f'<figure class="{cls}"{attrs}>',
           f'<h3 class="bx-title">{esc(run["title"])}</h3>', f'<p class="bx-sub">{esc(run["sub"])} {esc(what)}</p>']
    if design == "B" or scatter:
        items = []
        for ph in run["tallies"]:
            counts = {v: ph[v] for v in ("win", "loss", "tie")}
            lead = max(("win", "loss", "tie"), key=lambda v: (counts[v], -("win", "loss", "tie").index(v)))

            def rng(v):
                lo, hi = ph[v + "_range"]
                return f"by {_bfx(lo)}" if abs(hi - lo) < 1e-12 else f"by {_bfx(lo)} to {_bfx(hi)}"
            parts = [{"win": f"faster, {rng('win')}" if counts["win"] else "",
                      "loss": f"slower, {rng('loss')}" if counts["loss"] else "",
                      "tie": f"within the {pct} noise of the fastest"}[lead]]
            for v, word in (("win", "faster"), ("loss", "slower"), ("tie", f"within the {pct} noise")):
                if v != lead and counts[v]:
                    parts.append(f"{counts[v]} {word}")
            items.append(f'<li><span class="k">{esc(ph["title"])}</span><b>{counts[lead]} of {ph["n"]}</b>'
                         f'<small>{esc("; ".join(parts))}</small></li>')
        out.append(f'<ul class="bx-tally">{"".join(items)}</ul>')
    if not compact:
        out.append('<div class="bx-chart"></div>')
    if compact or not table:
        what_more = "Every matrix, with both times" if scatter else "Every case, with every implementation"
        # the landing page (page None) sits at the site root, above the docs pages
        anchor = "results-with-the-current-version"
        href = (f'{page_url("performance/benchmarks")}#{anchor}' if page is None
                else rel(page, "performance/benchmarks", anchor))
        out.append(f'<p class="bx-more"><a href="{href}">'
                   f'{what_more}</a></p>')
    e = run["env"]
    cpu = re.sub(r"\((R|TM)\)", "", e["cpu"]).strip()
    out.append(f'<p class="bx-note">{esc(cpu)}, {e["threads"]} threads, PyTorch {esc(e["torch"].split("+")[0])}, '
               f'Scorch at {esc(e["commit"])}, measured {esc(e["date"])}. Each speedup is the geometric mean of two passes\' '
               f'median ratios. An A/A test, one Scorch implementation timed as two, puts 95% of cells within {pct}; '
               f'a difference inside that band is not distinguishable from none.</p>')
    for k in run.get("not_run", []):
        out.append(f'<p class="bx-note">{esc(k["arm"])} did not run on this machine: {esc(k["reason"])}.</p>')
    if run.get("skipped"):
        out.append('<p class="bx-note">Not timed:</p><ul class="bx-skips">' + "".join(
            f'<li>{esc(k["group"])}: {k["n"]} {"case" if k["n"] == 1 else "cases"}; {esc(k["reason"])}</li>'
            for k in run["skipped"]) + "</ul>")
    if not table:
        out.append("</figure>\n")
        return "".join(out)
    head_row = "".join(f"<th scope=\"col\">{esc(a['name'])}</th>" for a in run["arms"])
    rows = []
    for g in run["groups"]:
        for c in g["cells"]:
            tds = []
            for a in run["arms"]:
                v = c["arms"].get(a["id"])
                td = f'<td data-label="{esc(a["name"])}">'
                if not v:
                    tds.append(f"{td}—</td>")
                elif "median_s" in v:
                    sp = f" ({_bfx(v['speedup'])})" if a["kind"] != "base" and "speedup" in v else ""
                    tds.append(f"{td}{_bft(v['median_s'])}{sp}</td>")
                else:
                    tds.append(f"{td}{esc(v.get('status', '—'))}</td>")
            label = f"{g['title']}: {c['name']}" + (f", {c['detail']}" if c["detail"] else "")
            rows.append(f"<tr><th scope=\"row\">{esc(label)}</th>{''.join(tds)}</tr>")
    out.append(f'<details><summary>The numbers as a table</summary><div class="bx-tbl"><table>'
               f'<thead><tr><th scope="col">Cell</th>{head_row}</tr></thead><tbody>{"".join(rows)}</tbody>'
               f"</table></div></details></figure>\n")
    return "".join(out)


def first_paragraph(path: str) -> str:
    """The first sentence of a docs page's first paragraph, as the reader sees it:
    rendered by the page's own Markdown renderer, so roles show their link text and
    identifiers keep their underscores."""
    text = (DOCS / f"{path}.md").read_text()
    text = re.sub(r"^---\n.*?\n---\n", "", text, flags=re.S)
    text = re.sub(r"```.*?```|:::.*?:::", "", text, flags=re.S)
    text = re.sub(r"^\([\w-]+\)=[ \t]*$\n?", "", text, flags=re.M)
    for block in re.split(r"\n\s*\n", text):
        b = block.strip()
        if not b or b.startswith(("#", "<", "|", "-", ">", ":", "!")):
            continue
        t = text_of(Renderer(path, TITLES).md.render(b))
        m = re.match(r"(.+?[.!?])(\s|$)", t)
        return (m.group(1) if m else t)[:220]
    return ""


# ---------------------------------------------------------------------------
# Landing page and assets
# ---------------------------------------------------------------------------

def build_404():
    """The page Cloudflare serves for a missing path; links are absolute because it is
    served at whatever path was requested."""
    src = (SRC / "404.html").read_text()
    src = src.replace("<!--HEAD-->", head("/")).replace("<!--NAV-->", nav("/", "")).replace("<!--FOOTER-->", footer("/")).replace("<!--SEARCH-->", SEARCH_DIALOG)
    (OUT / "404.html").write_text(src)


def build_landing():
    src = (SRC / "index.html").read_text()
    root = "./"
    src = src.replace("<!--HEAD-->", head(root, "")).replace("<!--NAV-->", nav(root, "")).replace("<!--FOOTER-->", footer(root)).replace("<!--SEARCH-->", SEARCH_DIALOG)
    # <!--BENCH:B--> (or :A): the benchmark figures of every workload, side by side
    # A workload with more cells than BENCH_MANY gets its counts, not a row per cell, and
    # its table stays on the docs page; a scatter figure's size does not grow with its cells.
    # With runs from more than one machine, a tab per machine selects the figures shown.
    def landing_figure(r, design):
        many = bench_cells(r) > BENCH_MANY
        return bench_figure(r["workload"], design, None, compact=many and r.get("form") != "scatter", table=not many,
                            machine=bench_machine(r))
    src = re.sub(r"<!--BENCH:([AB])-->", lambda mt: bench_set("home", lambda m: '<div class="bx-pair">' + "".join(
        landing_figure(r, mt.group(1)) for r in bench_runs() if bench_machine(r) == m) + "</div>"), src)

    def repl(m):
        lang = m.group(1)
        code = html.unescape(m.group(2))
        if LANG_ALIAS.get(lang.lower(), lang.lower()) == "bibtex":
            return bibtex_pre(code)
        return code_pre(code, lang)
    src = re.sub(r'<pre class="hl-src" data-lang="(\w+)">(.*?)</pre>', repl, src, flags=re.S)
    src = src.replace('<div class="code"><pre>', '<div class="code hl"><pre>')
    src = src.replace('<div class="code"><pre class="lines"', '<div class="code hl"><pre class="lines"')
    (OUT / "index.html").write_text(src)


def build_assets():
    a = OUT / "assets"
    for d in ("css", "js", "img", "fonts"):  # 404.html and index.html are built below
        shutil.copytree(SRC / d, a / d, dirs_exist_ok=True)
    v = a / "vendor"
    (v / "katex").mkdir(parents=True, exist_ok=True)
    kd = NODE / "katex" / "dist"
    shutil.copy(kd / "katex.min.js", v / "katex" / "katex.min.js")
    shutil.copy(kd / "katex.min.css", v / "katex" / "katex.min.css")
    shutil.copytree(kd / "fonts", v / "katex" / "fonts", dirs_exist_ok=True)
    shutil.copy(NODE / "mermaid" / "dist" / "mermaid.min.js", v / "mermaid.min.js")


# Internal links are written as ``page.html`` while building and rewritten at the end to
# the URLs Cloudflare serves without a redirect: ``page`` for a page and ``dir/`` for
# ``dir/index.html`` (Workers static assets, html_handling "auto-trailing-slash").
_HTML_LINK = re.compile(r'href="(?![a-zA-Z][a-zA-Z0-9+.-]*:|//)([^"#?]*?)\.html((?:#[^"]*)?)"')
_SEARCH_URL = re.compile(r'"u": "([^"]*?)\.html')


def _clean(path: str) -> str:
    if path == "index":
        return "./"
    if path.endswith("/index"):
        return path[: -len("index")]
    return path


def clean_urls():
    for page in OUT.rglob("*.html"):
        text = page.read_text()
        page.write_text(_HTML_LINK.sub(lambda m: f'href="{_clean(m.group(1))}{m.group(2)}"', text))
    index = OUT / "docs" / "search-index.js"
    index.write_text(_SEARCH_URL.sub(lambda m: f'"u": "{_clean(m.group(1))}', index.read_text()))


# Paths on a developer's machine must never reach a published page (docstrings are
# published on the API pages). Caches a user's own Scorch run creates are allowed.
_PRIVATE = re.compile(
    r"~/\.cache/(?!torch_extensions/|scorch(?:/|(?![\w-]))|scorch_suitesparse)"
    r"|/Users/[A-Za-z]|/home/[A-Za-z]|/scratch/"
)


def check_private() -> list[str]:
    found = []
    for f in OUT.rglob("*"):
        if f.suffix in (".html", ".js", ".xml", ".txt") and f.is_file():
            for m in _PRIVATE.finditer(f.read_text(errors="replace")):
                found.append(f"{f.relative_to(OUT)}: {m.group(0)}")
    return found


# Docs pages that moved: old docs path -> new docs path. Each becomes a permanent redirect
# in dist/_redirects, which Workers static assets apply before serving a file, for the
# clean URL and for the ``.html`` one. The build stops if an old page still exists or a
# new one does not.
REDIRECTS = {
    "tutorials/sparse_transformer": "tutorials/sparse_attention",
}


def write_redirects():
    lines = []
    for old, new in REDIRECTS.items():
        if (DOCS / f"{old}.md").exists():
            raise SystemExit(f"redirect from {old}: that page still exists")
        if not (DOCS / f"{new}.md").exists():
            raise SystemExit(f"redirect from {old} to {new}: no such page")
        for source in (page_url(old), f"docs/{old}.html"):
            lines.append(f"/{source} /{page_url(new)} 301")
    if lines:
        (OUT / "_redirects").write_text("\n".join(lines) + "\n")


def write_robots():
    """robots.txt, and sitemap.xml when the site address is known."""
    lines = ["User-agent: *", "Allow: /"]
    if SITE_URL:
        urls = [""] + sorted(
            page_url(str(p.relative_to(OUT / "docs").with_suffix("")))
            for p in (OUT / "docs").rglob("*.html")
        )
        (OUT / "sitemap.xml").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            + "".join(f"  <url><loc>{SITE_URL}/{u}</loc></url>\n" for u in urls)
            + "</urlset>\n"
        )
        lines.append(f"Sitemap: {SITE_URL}/sitemap.xml")
    (OUT / "robots.txt").write_text("\n".join(lines) + "\n")


def main():
    sys.path.insert(0, str(HERE))
    from api import extract

    API.update(extract(REPO / "src", DOCS))
    errors = {k: v["error"] for k, v in API.items() if "error" in v}
    if errors:
        for k, v in errors.items():
            print(f"error: cannot document {k}: {v}", file=sys.stderr)
        return 1
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    build_assets()
    build_landing()
    build_404()
    n, s = build_docs()
    clean_urls()
    write_redirects()
    write_robots()
    private = check_private()
    if private:
        for p in private:
            print(f"error: a private path is in the output: {p}", file=sys.stderr)
        return 1
    print(f"landing + {n} docs pages, {s} search entries -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
